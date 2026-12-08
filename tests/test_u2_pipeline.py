"""Delivered Rev 10 parity, blind controls, and Astra evaluator regressions."""

from collections import defaultdict
from copy import deepcopy
from hashlib import file_digest
from itertools import permutations
import json
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from apau_vocal import audio_ops, vocal_dsp
from apau_vocal.audio_ops import SAMPLE_RATE, SourceLedger, check_task_audio, masking_band_aucs_multires, read_mono
from apau_vocal.baselines import BASELINE_THRESHOLDS, run_baselines
from apau_vocal.cli import main
from apau_vocal.eval_u2 import evaluate_answer, evaluate_submission_file, load_submission, load_task_truth
from apau_vocal.schemas import EVENT_TRACK, EVENT_TYPES, MIX_IDS, WINDOW_IDS, build_answer_contract, build_rubric
from apau_vocal.schemas import validate_submission
from apau_vocal.u2_spec import Clip, UNSAFE_MIXES, render_prompt_md

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "u2_vocal_qc"
PUBLIC = TASK / "input"
PRIVATE = TASK / "private"
STAGING = ROOT / "staging_vocalset" / "FULL"
LOCKED_WAV_HASHES = {
    "mix_01": "78c030a994feeaf8adcecf90683ca3cfe45b1913c128db1ef36385cea9976bf7",
    "mix_02": "90d09d3fea642bdb2ccc34c707a4fa17c80ddf34731989ac1a21cb137dd81884",
    "mix_03": "a696d54e61c6eecb08d4b6f325c4e2296cad5b062659963be715f9ab8ec0eb28",
    "mix_04": "c2932e643ba99794cd750c0374db46ca01d549b0b8c344c6f668af69018b6566",
    "mix_05": "3881f9039f1ef6757e9587f721da1715bd4f42d0235a792b2f7d307338ba8488",
    "mix_06": "990f4dd9a623a83eff0edf8d735cf4c4255ce8a8b25244497d7ce9ec760f5c82",
    "scene_01": "db5ac8c95b4db6ae60c42857da27e82e1a5adf9bf1c1a5bf88c44ff185c01440",
    "scene_02": "6b92799204e15d9e3660a313e2b6ca1dbdff80a0f05345e8009b7bca042a1098",
}


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def event(start, end, label, evidence="Audible technique."):
    return {"track_id": EVENT_TRACK, "start_sec": start, "end_sec": end, "event_type": label,
            "evidence": evidence}


class DeliveredAudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audio = check_task_audio(TASK)
        cls.manifest = json.loads((PRIVATE / "source_manifest.json").read_text(encoding="utf-8"))

    def test_audio_formats_duration_levels_and_masking(self):
        self.assertTrue(self.audio["ok"], self.audio["errors"])
        self.assertEqual(self.audio["total_duration_sec"], 94.8)
        files = self.audio["files"]
        self.assertEqual(set(files), set(LOCKED_WAV_HASHES))
        for name, info in files.items():
            with self.subTest(track=name):
                self.assertEqual((info["sample_rate"], info["channels"], info["subtype"]), (48000, 1, "PCM_24"))
                self.assertLessEqual(info["peak_dbfs"], -1.49)
                if name in MIX_IDS:
                    self.assertEqual(info["frames"], 182400)
                    self.assertAlmostEqual(info["rms_dbfs"], -18.0, delta=0.1)
        self.assertEqual(files["scene_01"]["frames"], 1920000)
        self.assertEqual(files["scene_02"]["frames"], 1536000)
        self.assertEqual(set(self.audio["window_center_rms_dbfs"]), set(WINDOW_IDS))
        for level in self.audio["window_center_rms_dbfs"].values():
            self.assertAlmostEqual(level, -18.0, delta=0.2)
        self.assertEqual(len(self.audio["masking_aucs"]), 6)
        self.assertTrue(all(0.35 < auc < 0.65 for auc in self.audio["masking_aucs"].values()))
        sweep = self.audio["band_sweep"]
        self.assertEqual(sweep["band_count"], 846)
        self.assertEqual(sweep["w1024_w8192_perfect_count"], 0)
        self.assertEqual(sweep["three_or_more_estimators"], {})

    def test_locked_wav_parity_and_stem_calibration(self):
        self.assertEqual({name: info["sha256"] for name, info in self.audio["files"].items()}, LOCKED_WAV_HASHES)
        windows = self.manifest["build_diagnostics"]["scene_02_windows"]
        self.assertEqual(set(windows), set(WINDOW_IDS))
        for name, stats in windows.items():
            with self.subTest(window=name):
                self.assertAlmostEqual(stats["center_overlay_to_bed_ratio"], 1.15, delta=1e-6)
                self.assertAlmostEqual(stats["local_lbr_db"], 2.5, delta=1e-6)
        anchors = self.manifest["build_diagnostics"]["pitch_anchors"]
        self.assertEqual(len(anchors), 3)
        for stats in anchors.values():
            self.assertLessEqual(3.0, abs(stats["backing_f0_delta_st"]))
            self.assertLessEqual(abs(stats["backing_f0_delta_st"]), 7.0)
            self.assertGreaterEqual(stats["min_peak_relative_db"], -14.0)

    def test_round_7_fft_stopband_preserves_separation(self):
        signals = [read_mono(PUBLIC / f"{mix}.wav")[0] for mix in MIX_IDS]
        # The first reported Round 7 stopband is outside the fixed 846-band grid.
        with patch.object(audio_ops, "_SWEEP_BANDS", (("stopband_probe", 23200.0, 23300.0),)):
            aucs = masking_band_aucs_multires(signals, [True, False, False, False, False, True])
        for estimator in ("FFT_RECT", "FFT_HANN"):
            self.assertEqual(aucs[estimator]["stopband_probe"], 0.0)

    def test_source_intervals_and_hashes(self):
        files = {row["path"]: row for row in self.manifest["files"]}
        by_hash = defaultdict(list)
        self.assertEqual(len(files), 44)
        for rel, metadata in files.items():
            self.assertEqual(PurePosixPath(rel).as_posix(), rel)
            self.assertFalse(PurePosixPath(rel).is_absolute())
            self.assertNotIn("..", PurePosixPath(rel).parts)
            self.assertEqual(digest(STAGING / rel), metadata["sha256"])
        intervals = self.manifest["intervals"]
        self.assertEqual(len(intervals), 81)
        for row in intervals:
            metadata = files[row["rel"]]
            lo, hi = row["start_frame"], row["end_frame"]
            self.assertTrue(0 <= lo < hi <= metadata["source_frames"])
            by_hash[metadata["sha256"]].append((lo, hi))
        self.assertEqual(len(by_hash), 44)
        for spans in by_hash.values():
            spans.sort()
            self.assertTrue(all(previous[1] <= current[0] for previous, current in zip(spans, spans[1:])))

    def test_source_ledger_rejects_overlap_by_hash(self):
        actual = self.manifest["files"][0]["path"]
        data = (STAGING / actual).read_bytes()
        with TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp)
            for name in ("source.wav", "alias.wav"):
                (root / name).write_bytes(data)
            ledger = SourceLedger(root)
            ledger.read("first", "lead", Clip("source.wav", 0.0, 0.1))
            ledger.read("second", "lead", Clip("alias.wav", 0.1, 0.2))
            with self.assertRaisesRegex(ValueError, "SOURCE OVERLAP"):
                ledger.read("third", "lead", Clip("alias.wav", 0.05, 0.15))
            self.assertEqual(len(ledger.intervals), 2)

    def test_task_files_have_no_machine_paths_or_stale_assets(self):
        leaked = re.compile(r"(?i)(?:[a]utumn|[a]ppdata|[a-z]:[\\/]+[u]sers)")
        for path in TASK.rglob("*"):
            if path.is_file() and path.suffix in {".md", ".json", ".csv"}:
                self.assertIsNone(leaked.search(path.read_text(encoding="utf-8")), path.name)
        self.assertEqual(
            {p.name for p in PUBLIC.iterdir()},
            {f"{name}.wav" for name in LOCKED_WAV_HASHES} | {"prompt.md", "answer_contract.json", "technique_windows.json"},
        )
        required = {"ground_truth.json", "gt_submission.json", "rubric.json", "source_manifest.json",
                    "gt_report.md", "decoys.csv"}
        self.assertEqual({p.name for p in PRIVATE.iterdir()} - {"baseline_report.json", "baseline_report.md"},
                         required)


class EvaluatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.truth, cls.decoys = load_task_truth(TASK)
        cls.gold = load_submission(PRIVATE / "gt_submission.json")

    def setUp(self):
        self.answer = deepcopy(self.gold)
        self.mixes = self.answer["part_a"]["mix_assessments"]
        self.events = self.answer["part_b"]["events"]
        self.windows = self.answer["part_b"]["technique_windows"]
        self.anchor = next(row for row in self.events if row.get("pitch_note") == "F#3")

    def score(self):
        return evaluate_answer(self.answer, self.truth, self.decoys, simulate_judges=True)

    def test_gold_schema_contract_and_rubric(self):
        self.assertEqual(validate_submission(self.answer), [])
        self.assertEqual(json.loads((PUBLIC / "answer_contract.json").read_text(encoding="utf-8")), build_answer_contract())
        self.assertEqual((PUBLIC / "prompt.md").read_text(encoding="utf-8"), render_prompt_md())
        self.assertIn("合并覆盖达到有效重叠", render_prompt_md())
        self.assertIn("顺序无关、不因额外误报行恢复", render_prompt_md())
        rubric = build_rubric()
        self.assertEqual(rubric["schema_version"], "apau_v3.1_mu_v2.6")
        self.assertEqual([child["weight"] for parent in rubric["parents"] for child in parent["children"]],
                         [5, 15, 5, 15, 15, 5, 10, 6, 6, 6, 6, 6])
        self.assertEqual([row["max_score"] for row in rubric["caps"]], [45.0, 28.0])
        result = self.score()
        self.assertEqual(result["final_score"], 100.0)
        self.assertEqual(result["parts"], {"A": 25.0, "B": 45.0, "C": 30.0})

    def test_schema_rejects_malformed_rows(self):
        self.mixes[1].update(evidence="\t  \r\n", verdict="new label", backing_confounder=1)
        self.events[0].update(start_sec=True, end_sec=float("inf"), evidence="", pitch_note="A4\n")
        self.events[1]["start_sec"] = 10 ** 500
        self.windows[0].update(dsp_trap_note="　 ", technique=[])
        self.answer["part_c_rationales"]["q5"] = "  "
        self.answer["part_c_decisions"]["q2_verdict"] = {}
        self.answer["unknown"] = 1
        self.windows.append(dict(self.windows[0]))
        errors = validate_submission(self.answer)
        for field in ("evidence", "verdict", "backing_confounder", "start_sec", "end_sec", "pitch_note",
                      "dsp_trap_note", "technique", "part_c_rationales.q5", "q2_verdict", "unknown", "array length"):
            self.assertTrue(any(field in error for error in errors), (field, errors))

    def test_formal_judges_and_ungrounded_claim(self):
        judges = {f"U2V_C{i}": {"verdict": "TRUE"} for i in range(1, 6)}
        self.assertEqual(evaluate_answer(self.answer, self.truth, self.decoys, judge_results=judges)["final_score"], 100)
        judges["D_UNGROUNDED_CLAIM"] = "TRUE"
        result = evaluate_answer(self.answer, self.truth, self.decoys, judge_results=judges)
        self.assertEqual((result["final_score"], result["deduction"]), (90.0, 10.0))
        judges["U2V_C1"] = "UNKNOWN"
        self.assertEqual(evaluate_answer(self.answer, self.truth, self.decoys, judge_results=judges)["final_score"], 84.0)

    def test_formal_errors(self):
        valid = {f"U2V_C{i}": "TRUE" for i in range(1, 6)}
        for kwargs in ({}, {"judge_results": {1: "TRUE"}},
                       {"judge_results": {**valid, "U2V_C1": {"verdict": []}}},
                       {"judge_results": {**valid, "D_UNGROUNDED_CLAIM": False}},
                       {"judge_results": valid, "simulate_judges": True}):
            with self.subTest(kwargs=kwargs):
                result = evaluate_answer(self.answer, self.truth, self.decoys, **kwargs)
                self.assertEqual(result["status"], "EVAL_ERROR")
                self.assertIsNone(result["final_score"])

    def test_unsafe_selection_and_wrong_keep(self):
        for selection in UNSAFE_MIXES:
            self.answer["part_a"]["selected_mix"] = selection
            self.assertEqual(self.score()["final_score"], 0)
        self.answer["part_a"]["selected_mix"] = "mix_04"
        result = self.score()
        self.assertTrue(result["cap_wrong"])
        self.assertEqual(result["final_score"], 45.0)

    def test_one_l2_hit_triggers_attribution_cap_even_with_perfect_part_a(self):
        removed = [row["start_sec"] for row in self.truth["part_b"]["events"] if row["difficulty"] == "L2"][1:]
        self.events[:] = [row for row in self.events if row["start_sec"] not in removed]
        result = self.score()
        self.assertEqual(result["parts"]["A"], 25.0)
        self.assertEqual(result["metrics"]["L2_HITS"], 1)
        self.assertTrue(result["cap_attr"])
        self.assertEqual(result["final_score"], 28.0)

    def test_one_sample_decoy_graze(self):
        self.events.append(event(4.49, 4.50 + 1 / SAMPLE_RATE, "唇颤音"))
        result = self.score()
        self.assertEqual(result["metrics"]["DECOY_DISTINCT_FP"], 0)
        self.assertEqual(result["metrics"]["TRUE_FP"], 1)

    def test_matched_event_cannot_swallow_decoy(self):
        next(row for row in self.events if row["start_sec"] == 14.60)["start_sec"] = 11.75
        result = self.score()
        self.assertEqual(result["metrics"]["L1_HITS"], 7)
        self.assertEqual(result["metrics"]["TRUE_FP"], 0)
        self.assertEqual(result["metrics"]["DECOY_DISTINCT_FP"], 1)
        self.assertEqual(result["deduction"], 10.0)

    def test_four_fragments_are_unioned(self):
        for i in range(4):
            start = 4.50 + i * 0.5875
            self.events.append(event(start, start + 0.5874, "唇颤音"))
        result = self.score()
        self.assertEqual(result["metrics"]["DECOY_DISTINCT_FP"], 1)
        self.assertEqual(result["parts"]["C"], 24.0)

    def test_union_does_not_double_count_overlapping_fragments(self):
        self.events.extend(event(4.50, 4.86, "唇颤音") for _ in range(3))
        self.assertEqual(self.score()["metrics"]["DECOY_DISTINCT_FP"], 0)

    def test_equal_time_pitch_tie(self):
        index = self.events.index(self.anchor)
        other = dict(self.anchor, pitch_note="C4")
        self.events.insert(index, other)
        before = self.score()
        self.events[index:index + 2] = [self.anchor, other]
        self.assertEqual(before, self.score())
        self.assertEqual(before["metrics"]["B3_PITCH_HITS"], 2)

    def test_three_equal_time_pitch_rows_all_six_permutations(self):
        index = self.events.index(self.anchor)
        rows = [self.anchor, dict(self.anchor, evidence="   "), dict(self.anchor, pitch_note="G5")]
        self.events[index:index + 1] = rows
        initial = self.score()
        self.assertEqual(initial["metrics"]["B3_PITCH_HITS"], 2)
        for order in permutations(rows):
            self.events[index:index + 3] = order
            self.assertEqual(initial, self.score())

    def _offset_pitch_pair(self):
        i = self.events.index(self.anchor)
        self.events[i:i + 1] = [dict(self.anchor, start_sec=9.32, end_sec=10.62, pitch_note=note)
                                for note in ("F#3", "G5")]

    def test_third_offset_pitch_cannot_restore_credit(self):
        self._offset_pitch_pair()
        before = self.score()
        self.events.append(self.anchor)
        after = self.score()
        self.assertEqual(before["metrics"]["B3_PITCH_HITS"], 2)
        self.assertEqual(after["metrics"]["B3_PITCH_HITS"], 2)

    def test_fourth_rule_a_event_cannot_restore_credit(self):
        self._offset_pitch_pair()
        self.events.append(self.anchor)
        next(row for row in self.events if row.get("pitch_note") == "B3")["pitch_note"] = "E5"
        before = self.score()
        self.events.append(event(10.06, 10.96, "唇颤音"))
        after = self.score()
        self.assertEqual(before["metrics"]["B3_PITCH_HITS"], 1)
        self.assertEqual(after["metrics"]["B3_PITCH_HITS"], 1)
        self.assertLessEqual(after["final_score"], before["final_score"])

    def test_round_6_near_edge_pair_and_false_event(self):
        self.events.remove(self.anchor)
        next(row for row in self.events if row.get("pitch_note") == "B3")["pitch_note"] = "E5"
        base = list(self.events)
        pair = (dict(self.anchor, start_sec=9.75, end_sec=11.05),
                dict(self.anchor, start_sec=9.82, end_sec=11.12, pitch_note="G5"))
        false = event(10.55, 11.45, "唇颤音")
        for additions, expected in ((pair, 89.36), ((*pair, false), 88.17)):
            for positions in permutations(range(len(base) + len(additions)), len(additions)):
                placed = dict(zip(positions, additions))
                remaining = iter(base)
                self.events[:] = [placed[i] if i in placed else next(remaining)
                                  for i in range(len(base) + len(additions))]
                result = self.score()
                self.assertEqual(result["final_score"], expected)
                self.assertEqual(result["metrics"]["B3_PITCH_HITS"], 1)

    def test_duplicate_mix_id_preserves_deduction(self):
        self.mixes[0].update(verdict="主唱唇颤混入", disposition="退回重选主唱轨")
        self.mixes[3]["verdict"] = "主唱唇颤混入"
        before = self.score()
        self.mixes[3] = dict(self.mixes[0])
        after = self.score()
        self.assertEqual(before["deduction"], 10.0)
        self.assertEqual(after["deduction"], 10.0)
        self.assertLessEqual(after["final_score"], before["final_score"])

    def test_duplicate_window_id_preserves_deduction(self):
        self.windows[0]["technique"] = "主唱气泡_伴奏平稳"
        self.windows[1]["technique"] = "双声部均平稳"
        before = self.score()
        self.windows[1] = dict(self.windows[0])
        after = self.score()
        self.assertEqual(before["deduction"], 10.0)
        self.assertEqual(after["deduction"], 10.0)
        self.assertLessEqual(after["final_score"], before["final_score"])

    def test_contradictory_masked_and_lead_fault_dispositions(self):
        for verdicts in ({"伴奏掩蔽主唱"}, {"主唱唇颤混入", "主唱气泡音混入"}):
            with self.subTest(verdicts=verdicts):
                self.mixes[:] = deepcopy(self.gold["part_a"]["mix_assessments"])
                for row in self.mixes:
                    if row["verdict"] in verdicts:
                        row["disposition"] = "核验放行"
                self.assertLessEqual(self.score()["parts"]["C"], 18.0)

    def test_whitespace_mix_evidence_removes_c_credit(self):
        self.mixes[1]["evidence"] = "   "
        self.assertEqual(self.score()["parts"]["C"], 12.0)
        self.assertEqual(self.score()["final_score"], 82.0)

    def test_rule_a_removal_does_not_clear_blank_event_evidence(self):
        self.events[0]["evidence"] = "   "
        before = self.score()
        self.events.append(event(1.90, 4.15, "唇颤音"))
        after = self.score()
        self.assertEqual(before["parts"]["C"], 18.0)
        self.assertEqual(after["parts"]["C"], 18.0)
        self.assertLess(after["final_score"], before["final_score"])

    def test_malformed_types_do_not_raise(self):
        for malformed in ([], {}, True, False, None):
            with self.subTest(malformed=malformed):
                self.mixes[0]["mix_id"] = malformed
                self.mixes[1]["verdict"] = malformed
                self.events.append({"track_id": malformed, "start_sec": True, "end_sec": 2.0,
                                    "event_type": malformed, "evidence": "x"})
                self.windows[0]["window_id"] = malformed
                self.windows[1]["technique"] = malformed
                self.answer["part_a"]["selected_mix"] = "mix_03"
                self.assertEqual(self.score()["status"], "OK")
                self.answer["part_a"]["selected_mix"] = malformed
                self.assertEqual(self.score()["status"], "EVAL_ERROR")

    def test_mix_id_rename_invariance(self):
        swap = {"mix_01": "mix_03", "mix_03": "mix_01"}
        truth = deepcopy(self.truth)
        for payload in (truth, self.answer):
            mixes = payload["part_a"]
            mixes["selected_mix"] = swap[mixes["selected_mix"]]
            for row in mixes["mix_assessments"]:
                row["mix_id"] = swap.get(row["mix_id"], row["mix_id"])
        truth["part_a"]["unsafe_mixes"] = [swap.get(name, name) for name in truth["part_a"]["unsafe_mixes"]]
        self.assertEqual(evaluate_answer(self.answer, truth, self.decoys, simulate_judges=True)["final_score"], 100.0)

    def test_rule_a_three_label_stack_uses_all_bounds(self):
        # These added labels overlap the anchor simultaneously but individually
        # fall below the two-label threshold. The long row still counts for the stack.
        self.events.extend([event(9.95, 10.95, "气泡音"), event(9.80, 20.10, "二音颤音")])
        result = self.score()
        self.assertEqual(result["metrics"]["L1_HITS"], 6)
        self.assertEqual(result["metrics"]["B3_PITCH_HITS"], 2)
        self.assertGreaterEqual(result["metrics"]["TRUE_FP"], 3)

    def test_markdown_quantitative_result(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp) / "assessment.md"
            path.write_text("# Report\n\n```json\n{}\n```\n\n## 定量结果\n\n```json\n"
                            + json.dumps(self.answer, ensure_ascii=False) + "\n```\n", encoding="utf-8")
            self.assertEqual(load_submission(path), self.answer)
            result = evaluate_submission_file(TASK, path, simulate_judges=True)
            self.assertEqual(result["final_score"], 100.0)


class BaselineTests(unittest.TestCase):
    def test_live_thresholds_and_attacker_input_scope(self):
        reads = []

        def read_public_audio(path):
            self.assertEqual(path.parent.resolve(), PUBLIC.resolve())
            reads.append(path.stem)
            return read_mono(path)

        with patch.object(vocal_dsp, "read_mono", side_effect=read_public_audio):
            result = run_baselines(TASK, write_reports=False)
        self.assertEqual(len(reads), 32)
        self.assertEqual(set(reads), set(LOCKED_WAV_HASHES))
        self.assertTrue(result["passed"], result["failed_checks"])
        rows = result["baselines"]
        for name, (operator, limit) in BASELINE_THRESHOLDS.items():
            with self.subTest(baseline=name):
                self.assertEqual(rows[name]["result"]["status"], "OK")
                self.assertTrue(rows[name]["passed"])
                if operator == "==":
                    self.assertEqual(rows[name]["score"], limit)
                else:
                    self.assertLessEqual(rows[name]["score"], limit)
        self.assertIsNone(rows["human_1slip"]["threshold"])
        self.assertEqual(rows["human_1slip"]["result"]["metrics"]["L2_HITS"], 3)
        saved = PRIVATE / "baseline_report.json"
        if saved.exists():
            self.assertEqual(result, json.loads(saved.read_text(encoding="utf-8")))

    def test_cli_enforces_failed_threshold(self):
        with patch("apau_vocal.baselines.run_baselines", return_value={"passed": False}), patch("builtins.print"):
            self.assertEqual(main(["run-baselines", "--enforce-thresholds"]), 1)
            self.assertEqual(main(["run-baselines"]), 0)


if __name__ == "__main__":
    unittest.main()
