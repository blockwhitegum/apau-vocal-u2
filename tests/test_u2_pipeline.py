from __future__ import annotations

import csv
import io
import json
import math
import re
import struct
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from shutil import copytree
from unittest.mock import patch

import numpy as np
import soundfile as sf
from scipy import signal

from apau_vocal import chimera_dsp
from apau_vocal import v22_spec as v22
from apau_vocal.audio_ops import (
    apply_nasal_coupling, check_task_audio, decode_v22_pcm, measure_v22_audio, read_mono,
    sequence_clips, write_wav_24bit_48k,
)
from apau_vocal.baselines import build_blind_baseline, build_gt_submission, run_all_baselines
from apau_vocal.build_u2_task import build_u2_task
from apau_vocal.cli import main
from apau_vocal.eval_u2 import evaluate_u2
from apau_vocal.fetch_vocalset import RangeZipReader, profile_candidates
from apau_vocal.schemas import (
    build_u2_rubric_skeleton,
    load_json_or_report,
    load_u2_ground_truth,
    load_v22_task,
    midi_from_note_name,
    note_name_from_midi,
    validate_u2_payload,
    validate_source_split,
    v22_span,
    v22_window_matches,
)
from apau_vocal.v22_eval import prepare_submission, receipt_bindings

ROOT = Path(__file__).resolve().parents[1]
RATE = 48000
_FORMANTS = {
    "AH": (690, 1200, 2700), "EE": (410, 2110, 2900), "EH": (540, 1580, 2700),
    "OH": (565, 970, 2760), "OO": (450, 1050, 2650),
}


def _vocal(
    seconds, f0=220.0, *, vowel="AH", level=0.30, tilt=1.0, air=0.0, rough=0.0, vibrato=0.0, seed=23,
):
    """Harmonic voiced source through a three-formant vocal tract, with colored noise and modulation."""
    t = np.arange(round(seconds * RATE)) / RATE
    low, high = (f0, f0) if isinstance(f0, (int, float)) else f0
    pitch = np.linspace(low, high, t.size) * 2**(vibrato * np.sin(2 * np.pi * 5.8 * t) / 1200)
    phase = 2.0 * np.pi * np.cumsum(pitch) / RATE
    harmonics = min(44, int(12000 / max(low, high)))
    source = sum(np.sin(k * phase + k * 0.1) / k**tilt for k in range(1, harmonics + 1))
    for freq, width in zip(_FORMANTS[vowel], (100, 135, 170)):
        pole = np.exp(-np.pi * width / RATE)
        source = signal.lfilter([1 - pole], [1, -2 * pole * np.cos(2 * np.pi * freq / RATE), pole**2], source)
    source = source / np.max(np.abs(source))
    if air or rough:
        random = np.random.default_rng(seed)
        white = random.normal(0, 1, t.size)
        if air:
            sos = signal.butter(2, [220, 2800], btype="bandpass", fs=RATE, output="sos")
            source += air * signal.sosfilt(sos, white)
        if rough:
            sos = signal.butter(2, 1450, fs=RATE, output="sos")
            source += rough * (0.8 * np.sin(phase / 2) + signal.sosfilt(sos, white))
    envelope = np.minimum(1.0, np.minimum(t, t[-1] - t) / 0.035)
    return level * source * envelope


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _write_csv(path, labels, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(labels)
        writer.writerows(rows)


def _prediction(track, start, end, kind, note=""):
    return {
        "track_id": track, "start_sec": start, "end_sec": end, "event_type": kind,
        "pitch_note": note, "severity": 3, "evidence": "Synthetic test prediction",
    }


def _make_task(path):
    inputs, private = path / "input", path / "private"
    inputs.mkdir()
    private.mkdir()
    clean = _vocal(6, (216, 227), level=0.48, tilt=0.8)
    break_take = np.zeros(6 * RATE)
    break_take[:round(2.8 * RATE)] = _vocal(2.8, (220, 269), tilt=0.8, level=0.32)
    break_take[3 * RATE:] = _vocal(3, (385, 421), tilt=0.9, level=0.33)
    takes = [
        _vocal(6, (214, 225), tilt=1.75, level=0.048),
        _vocal(6, (211, 238), tilt=0.35, level=0.35, rough=0.26),
        _vocal(6, (217, 222), tilt=1.8, level=0.27, air=0.90),
        clean,
        apply_nasal_coupling(clean, RATE),
        break_take,
    ]
    for i, audio in enumerate(takes, 1):
        write_wav_24bit_48k(inputs / f"take_{i:02d}.wav", audio)
    phrase1 = np.zeros(16 * RATE)
    phrase2 = np.zeros(16 * RATE)

    def place(phrase, time, clip):
        i = round(time * RATE)
        phrase[i:i + clip.size] = clip

    release = _vocal(2.95, 233, level=0.35)
    end = round(0.65 * RATE)
    release[-end:] *= np.linspace(1.0, 0.0, end)
    place(phrase1, 0.20, release)
    place(phrase1, 3.35, _vocal(1.0, (220, 275)))
    place(phrase1, 4.50, _vocal(2.2, (343, 365), level=0.32))
    place(phrase1, 6.95, _vocal(2.05, 233, tilt=0.35, rough=0.25))
    place(phrase1, 9.15, _vocal(1.75, 225, tilt=1.5, air=0.85))
    place(phrase1, 11.40, _vocal(2.0, 220, vibrato=48))
    place(phrase1, 13.80, _vocal(1.95, 240, tilt=1.5, level=0.037))
    place(phrase2, 0.25, _vocal(2.85, 475, vowel="AH"))
    place(phrase2, 3.30, apply_nasal_coupling(_vocal(3.25, 490, vowel="OH"), RATE))
    place(phrase2, 6.80, _vocal(2.4, 523, vowel="EE", tilt=0.55))
    place(phrase2, 9.55, _vocal(2.20, (483, 555), vowel="EH", vibrato=145))
    place(phrase2, 12.20, _vocal(3.1, 574, vowel="OO"))
    for i, phrase in enumerate((phrase1, phrase2), 1):
        write_wav_24bit_48k(inputs / f"phrase_{i:02d}.wav", phrase)

    take_rows = [
        ("支撑不足偏虚", "必须重录", 5, 3, 1),
        ("声带挤卡", "必须重录", 1, 6, 5),
        ("漏气假声", "必须重录", 6, 1, 1),
        ("合格混声", "保留交付", 2, 5, 1),
        ("重鼻音泄漏", "必须重录", 3, 4, 1),
        ("换声断层", "必须重录", 4, 2, 1),
    ]
    assessments = [
        dict(zip(("verdict", "disposition", "drive_rank", "breathiness_rank", "grit_severity"), values),
             take_id=f"take_{i:02d}", evidence="Synthetic vocal fixture")
        for i, values in enumerate(take_rows, 1)
    ]
    _write_json(private / "part_a_gt.json", {
        "selected_take": "take_04", "unsafe_takes": ["take_02", "take_06"], "take_assessments": assessments,
    })
    _write_csv(
        private / "part_b_events_gt.csv",
        ["track_id", "start_sec", "end_sec", "event_type", "pitch_note", "severity", "difficulty", "event_id"],
        [
            ["phrase_01", 4.38, 4.50, "换声断层", "Eb4", 5, "L1", "e01"],
            ["phrase_01", 7.15, 8.65, "声带挤卡", "", 5, "L1", "e02"],
            ["phrase_01", 9.30, 10.70, "气息塌陷漏气", "", 4, "L2", "e03"],
            ["phrase_02", 3.45, 6.10, "鼻音泄漏", "", 4, "L2", "e04"],
            ["phrase_02", 9.80, 11.60, "音准失稳", "Db5", 3, "L2", "e05"],
        ],
    )
    _write_csv(private / "part_b_optional_events.csv", ["track_id", "start_sec", "end_sec", "event_type"], [
        ["phrase_01", 10.95, 11.26, "气息塌陷漏气"],
    ])
    _write_csv(private / "part_b_decoys.csv", ["track_id", "start_sec", "end_sec", "decoy_type"], [
        ["phrase_01", 2.55, 3.13, "release_decay"], ["phrase_01", 11.50, 12.90, "normal_vibrato"],
        ["phrase_01", 13.95, 15.50, "soft_pianissimo"], ["phrase_02", 7.00, 8.50, "oral_forward"],
    ])
    windows = [
        {"window_id": f"hv_{i:02d}", "track_id": "phrase_02", "start_sec": start, "end_sec": end}
        for i, (start, end) in enumerate(((1.0, 2.1), (7.1, 8.1), (12.5, 14.3)), 1)
    ]
    _write_json(inputs / "high_note_windows.json", {"windows": windows})
    _write_json(private / "part_b_vowels_gt.json", {"high_note_vowels": [
        {**window, "perceived_vowel": vowel} for window, vowel in zip(windows, ("AH", "EE", "OO"))
    ]})
    requires = [
        {"all": ["U2_A1", {"take_verdict": {"take_id": "take_02", "verdict": "声带挤卡"}}]},
        {"take_verdict": "take_03"},
        ["TAKE_VERDICT:take_05", {"event_hit": {"event_id": "e04", "event_type": "鼻音泄漏"}}],
        {"any": [{"vowel_hit": ["hv_01", "hv_02"]}, "VOWEL_HIT:hv_03"]},
        ["TAKE_DISPOSITION:take_06", {"type": "pitch_hit", "event_id": "e01"}],
    ]
    verdicts = ["必须重录", "必须重录", "必须重录", "听感纠偏LPC", "后期可修"]
    _write_json(private / "part_c_anchors.json", {"anchors": [
        {
            "anchor_id": f"q{i}", "requires_spec": spec, "verdict": verdict,
            "q": f"Anchor question {i}", "gt": {"verdict": verdict, "evidence": f"Control {i}"},
            "pass": f"Pass criterion {i}", "fail": f"Fail criterion {i}",
        }
        for i, (spec, verdict) in enumerate(zip(requires, verdicts), 1)
    ]})


class U2PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(dir=ROOT, prefix="u2-task-")
        cls.addClassCleanup(temp.cleanup)
        cls.path = Path(temp.name)
        _make_task(cls.path)
        cls.truth = load_u2_ground_truth(cls.path)
        cls.gold = build_gt_submission(cls.truth)

    def setUp(self):
        self.submission = deepcopy(self.gold)

    def score(self, **kwargs):
        return evaluate_u2(self.submission, self.truth, **kwargs)

    def test_full_baseline_run(self):
        self.assertTrue(check_task_audio(self.path)["ok"])
        work = self.path / "baselines"
        report = work / "report.md"
        with patch.object(chimera_dsp, "analyze_audio", wraps=chimera_dsp.analyze_audio) as analyze:
            result = run_all_baselines(self.path, work, report)
        self.assertEqual(analyze.call_count, 8)
        self.assertTrue(all(call.args[0].parent == self.path / "input" for call in analyze.call_args_list))
        results = result["baselines"]
        scores = {name: row["score"] for name, row in results.items()}
        self.assertTrue(result["passed"], scores)
        self.assertEqual(scores["gt"], 100.0)
        for name, redline in [("chimera_dsp", 45), ("blind", 15), ("spam_fp", 10), ("hedge", 10)]:
            self.assertLessEqual(scores[name], redline, scores)
        dsp = load_json_or_report(work / "chimera_dsp.json")
        self.assertEqual(len(dsp["part_a"]["take_assessments"]), 6)
        self.assertEqual(len(dsp["part_b"]["high_note_vowels"]), 3)
        self.assertTrue(dsp["part_b"]["events"])
        spam = results["spam_fp"]["evaluation"]
        hedge = results["hedge"]["evaluation"]
        self.assertEqual(spam["deductions"]["D_SPAM_FP"], 15)
        self.assertEqual(spam["details"]["hedged_disqualified"], 0)
        self.assertGreater(hedge["details"]["hedged_disqualified"], 100)
        self.assertEqual(hedge["details"]["total_tp"], 0)
        self.assertIn("| chimera_dsp |", report.read_text(encoding="utf-8"))
        self.assertEqual(load_json_or_report(report.with_suffix(".json"))["baselines"]["gt"]["score"], 100)
        with patch.object(chimera_dsp, "analyze_audio", side_effect=AssertionError("Blind baseline opened audio")):
            self.assertEqual(build_blind_baseline(self.path)["part_b"]["events"], [])

    def test_gold_score_and_check_modes(self):
        simulated = self.score(simulate_judges=True)
        self.assertEqual(simulated["status"], "OK")
        self.assertEqual(simulated["final_score"], 100.0)
        self.assertEqual(simulated["judge_mode"], "proxy_simulated")
        self.assertEqual(simulated["scores"]["program_subtotal_70"], 70)
        self.assertEqual(simulated["scores"]["text_subtotal_30"], 30)
        plain = self.score()
        self.assertEqual((plain["judge_mode"], plain["final_score"]), ("program_only", 70.0))
        self.assertEqual(len(plain["pending_judge_checks"]), 5)
        for i, check in enumerate(plain["pending_judge_checks"], 1):
            self.assertEqual(check, {
                "id": f"U2_C{i}", "route": "TEXT", "points": 6.0, "requires_passed": True,
                "q": f"Anchor question {i}", "gt": {"verdict": self.truth.anchors[i - 1].verdict, "evidence": f"Control {i}"},
                "pass": f"Pass criterion {i}", "fail": f"Fail criterion {i}",
            })
        self.submission["part_c_decisions"]["q1_verdict"] = "后期可修"
        self.assertEqual(self.score(simulate_judges=True)["scores"]["U2_C1"], 0.0)
        scored = self.score(
            judge_results={"U2_C1": "TRUE", "U2_C2": {"verdict": "UNKNOWN"}, "U2_C3": "FALSE", "q4": "TRUE"},
            simulate_judges=True,
        )
        self.assertEqual(scored["judge_mode"], "external")
        self.assertEqual(scored["scores"]["text_subtotal_30"], 15)
        self.assertEqual(len(scored["pending_judge_checks"]), 5)
        self.assertEqual(scored["final_score"], 85)

    def test_requires_on_each_objective_hit(self):
        self.submission["part_a"]["selected_take"] = "take_05"
        takes = self.submission["part_a"]["take_assessments"]
        takes[2]["verdict"] = "重鼻音泄漏"
        self.submission["part_b"]["events"] = [
            {**event, "pitch_note": "G4"} if event["event_type"] == "换声断层" else event
            for event in self.submission["part_b"]["events"] if event["event_type"] != "鼻音泄漏"
        ]
        self.submission["part_b"]["high_note_vowels"] = [
            self.submission["part_b"]["high_note_vowels"][0]
        ]
        forced = {f"U2_C{i}": "TRUE" for i in range(1, 6)}
        scored = self.score(judge_results=forced)
        self.assertEqual([check["requires_passed"] for check in scored["pending_judge_checks"]], [False] * 5)
        self.assertEqual(scored["scores"]["text_subtotal_30"], 0)
        self.submission["part_b"]["high_note_vowels"].append(self.gold["part_b"]["high_note_vowels"][2])
        self.assertEqual(self.score(judge_results=forced)["scores"]["U2_C4"], 6)
        anchors = [replace(self.truth.anchors[0], requires_spec={"unrecognized_check": "take_02"}), *self.truth.anchors[1:]]
        scored = evaluate_u2(self.gold, replace(self.truth, anchors=anchors), simulate_judges=True)
        self.assertFalse(scored["pending_judge_checks"][0]["requires_passed"])

    def test_caps_and_gate_applied_after_deductions(self):
        part_a = self.submission["part_a"]
        part_a["selected_take"] = "take_05"
        part_a["take_assessments"][2]["grit_severity"] = 4
        scored = self.score(simulate_judges=True)
        self.assertTrue(scored["gates"]["G_NO_UNSAFE_SELECT"]["passed"])
        self.assertTrue(scored["caps"]["CAP_WRONG_SELECT"]["triggered"])
        self.assertEqual(scored["deductions"]["D_BREATHY_AS_GRIT"], 10)
        self.assertEqual((scored["raw_score"], scored["final_score"]), (69.0, 55.0))
        for take in ("take_02", "take_06"):
            part_a["selected_take"] = take
            scored = self.score(simulate_judges=True)
            self.assertEqual(scored["gates"]["G_NO_UNSAFE_SELECT"]["verdict"], "FALSE")
            self.assertEqual((scored["raw_score"], scored["final_score"]), (69.0, 0.0))
            self.assertEqual(scored["scores"]["U2_A2"], 15)
        part_a["selected_take"] = "take_04"
        self.submission["part_b"]["events"] = self.gold["part_b"]["events"][2:]
        scored = self.score(simulate_judges=True)
        self.assertTrue(scored["caps"]["CAP_L1_MISS"]["triggered"])
        self.assertGreater(scored["raw_score"], 45.0)
        self.assertEqual(scored["final_score"], 45.0)
        self.submission["part_b"]["events"].append(self.gold["part_b"]["events"][1])
        self.assertEqual(self.score()["details"]["l1_recall"], 0.5)
        self.assertFalse(self.score()["caps"]["CAP_L1_MISS"]["triggered"])

    def test_part_a_direction_and_rank_gate(self):
        takes = self.submission["part_a"]["take_assessments"]
        takes[3]["verdict"] = "支撑不足偏虚"
        takes[4]["verdict"] = "支撑不足偏虚"
        result = self.score()
        self.assertEqual(result["scores"]["U2_A2"], 10.625)
        self.assertFalse(result["details"]["take_results"][3]["disposition_ok"])
        self.assertTrue(result["details"]["take_results"][4]["disposition_ok"])
        takes[0]["verdict"] = "重鼻音泄漏"
        result = self.score()
        self.assertEqual(result["details"]["verdict_acc"], 0.5)
        self.assertEqual(result["scores"]["U2_A3"], 10)
        for take in takes:
            take["drive_rank"] = 7 - take["drive_rank"]
        result = self.score()
        self.assertAlmostEqual(result["details"]["tau_drive"], -1.0)
        self.assertEqual(result["scores"]["U2_A3"], 5)
        takes[1]["verdict"] = "支撑不足偏虚"
        self.assertFalse(self.score()["details"]["rank_requires_passed"])
        self.assertEqual(self.score()["scores"]["U2_A3"], 0)

    def test_part_b_matching_boundaries_and_pitch_vowels(self):
        events = self.submission["part_b"]["events"]
        events[0].update(start_sec=4.63, end_sec=6.13, pitch_note="E4")  # 0.25 s from GT onset, 1.5 s long.
        events[1].update(start_sec=7.15 - 2.85, end_sec=7.15 + 0.90)  # Core coverage 0.6, length ratio 2.5.
        events[4]["pitch_note"] = "E5"
        self.submission["part_b"]["high_note_vowels"][2]["perceived_vowel"] = "OH"
        result = self.score()
        self.assertEqual(result["details"]["total_tp"], 5)
        self.assertEqual(result["details"]["pitch_events_hit"], 2)
        self.assertEqual(result["scores"]["U2_B3"], 2.5)
        self.assertAlmostEqual(result["scores"]["U2_B4"], 10 / 3, places=3)
        events[0]["end_sec"] += 0.01
        events[1]["start_sec"] -= 0.01
        result = self.score()
        self.assertEqual(result["details"]["l1_recall"], 0.0)
        self.assertEqual(result["scores"]["U2_B3"], 0.0)
        events.pop(4)
        self.assertEqual(self.score()["details"]["pitch_events_hit"], 0)
        self.assertEqual(self.score()["scores"]["U2_B3"], 0.0)

    def test_greedy_one_to_one_and_optional_exemption(self):
        events = self.submission["part_b"]["events"]
        optional = _prediction("phrase_01", 10.95, 11.26, "气息塌陷漏气")
        events.append(optional)
        result = self.score(simulate_judges=True)
        self.assertEqual((result["details"]["exempt_fp"], result["details"]["true_fp"]), (1, 0))
        self.assertEqual(result["final_score"], 100)
        events.insert(0, {**events[0], "start_sec": 4.53, "end_sec": 4.62})
        result = self.score()
        self.assertEqual(result["details"]["matches"][0]["prediction_index"], 1)
        self.assertEqual(result["details"]["true_fp"], 1)
        self.assertAlmostEqual(result["details"]["global_precision"], 5 / 6)
        self.assertAlmostEqual(result["scores"]["U2_B1"], 10 * 10 / 11, places=3)
        self.assertEqual(result["scores"]["U2_B1"], result["scores"]["U2_B2"])

    def test_rule_a_marks_both_predictions_and_blocks_exemptions(self):
        events = self.submission["part_b"]["events"]
        events += [
            _prediction("phrase_01", 4.56, 4.56, "音准失稳"),  # 0.12 s between short-event centers.
            _prediction("phrase_01", 10.95, 11.26, "气息塌陷漏气"),
            _prediction("phrase_01", 10.95, 11.26, "声带挤卡"),
            _prediction("phrase_02", 19.0, 20.0, "音准失稳"),
            _prediction("phrase_02", 19.25, 20.25, "声带挤卡"),  # IoU 0.60.
            _prediction("phrase_02", 25.0, 35.0, "鼻音泄漏"),
            _prediction("phrase_02", 25.0, 35.01, "鼻音泄漏"),
        ]
        result = self.score()
        details = result["details"]
        self.assertEqual(details["disqualified_prediction_indices"], [0, 5, 6, 7, 8, 9, 11])
        self.assertEqual((details["total_tp"], details["exempt_fp"], details["true_fp"]), (4, 0, 8))

    def test_deductions_and_twenty_point_cap(self):
        self.submission["part_a"]["take_assessments"][2]["verdict"] = "声带挤卡"
        events = self.submission["part_b"]["events"]
        events += [_prediction("phrase_01", 2.4, 2.56, "鼻音泄漏")]
        self.assertEqual(self.score(simulate_judges=True)["deductions"]["D_DECOY_FP"], 0)
        events += [_prediction("phrase_02", 7.10, 7.22, "鼻音泄漏")]
        scored = self.score(simulate_judges=True)
        self.assertEqual(scored["details"]["decoy_fp"], 2)
        self.assertEqual(scored["deductions"], {
            "D_BREATHY_AS_GRIT": 10, "D_DECOY_FP": 10, "D_SPAM_FP": 0,
            "D_DSP_OVERCLAIM": 10, "total_applied": 20,
        })
        events += [_prediction("phrase_02", 18 + i, 18.2 + i, "鼻音泄漏") for i in range(3)]
        self.assertEqual(self.score()["deductions"]["D_SPAM_FP"], 0)  # Exactly as many FPs as GT.
        events += [_prediction("phrase_02", 21.0, 21.2, "鼻音泄漏")]
        scored = self.score(judge_results={"D_DSP_OVERCLAIM": "TRUE"})
        self.assertEqual(scored["deductions"]["D_SPAM_FP"], 15)
        self.assertEqual(scored["deductions"]["D_DSP_OVERCLAIM"], 10)
        self.assertEqual(scored["deductions"]["total_applied"], 20)
        self.assertEqual(self.score(judge_results={"D_DSP_OVERCLAIM": "UNKNOWN"})["deductions"]["D_DSP_OVERCLAIM"], 0)

    def test_json_markdown_cli_and_rubric(self):
        json_path = self.path / "u2_diagnosis.json"
        md_path = self.path / "diagnosis.md"
        _write_json(json_path, self.gold)
        fence = "\x60" * 3
        md_path.write_text(
            f"# Analysis\n\n{fence}json\n{{}}\n{fence}\n\n## 定量结果\n\n{fence}json\n"
            + json.dumps(self.gold, ensure_ascii=False) + f"\n{fence}\n", encoding="utf-8-sig",
        )
        self.assertEqual(load_json_or_report(md_path), load_json_or_report(json_path))
        self.assertEqual(evaluate_u2(md_path, self.path, simulate_judges=True)["final_score"], 100)
        score = self.path / "score.json"
        self.assertEqual(main(["eval-u2", "--task-dir", str(self.path), "--diagnosis", str(md_path),
                               "--simulate-judges", "--out", str(score)]), 0)
        self.assertEqual(load_json_or_report(score)["final_score"], 100)
        rubric = self.path / "rubric.json"
        self.assertEqual(main(["export-rubric", "--task-id", "u2_fixture", "--task-dir", str(self.path),
                               "--out", str(rubric)]), 0)
        data = load_json_or_report(rubric)
        self.assertEqual((data["schema_version"], data["task_type"], data["scale"], data["gate_eval"]),
                         ("apau_v3.1_mu_v2.6", "U2", 100.0, "verdict"))
        self.assertEqual([parent["points"] for parent in data["parents"]], [40.0, 30.0, 30.0])
        checks = {check["id"]: check for group in data["parents"] for check in group["checks"]}
        self.assertEqual(checks["U2_A3"]["requires"], ["U2_A2_VERDICT_ACC>=0.50"])
        self.assertEqual(checks["U2_B3"]["requires"], ["PITCH_EVENTS_HIT>=1"])
        self.assertEqual(checks["U2_C1"]["requires"], ["AUX.U2_C1_REQUIRES"])
        self.assertEqual(checks["U2_C1"]["requires_spec"], self.truth.anchors[0].requires_spec)
        self.assertTrue(load_json_or_report(score)["aux"]["U2_C1_REQUIRES"])
        self.assertEqual(checks["U2_C5"]["route"], "TEXT")
        self.assertEqual(data["gates"], [{"gate_id": "G_NO_UNSAFE_SELECT", "route": "PROGRAM", "fail_if": "false"}])
        self.assertEqual({cap["cap_id"]: cap["cap"] for cap in data["caps"]}, {"CAP_WRONG_SELECT": 55, "CAP_L1_MISS": 45})
        self.assertEqual(data["deduction_cap"], 20)
        self.assertEqual({d["parent_id"]: d["points"] for d in data["deductions"]},
                         {"D_BREATHY_AS_GRIT": 10, "D_DECOY_FP": 10, "D_SPAM_FP": 15, "D_DSP_OVERCLAIM": 10})
        self.assertEqual(data["deductions"][-1]["verify"], "dual_high_v2")
        default = build_u2_rubric_skeleton("u2_blank")
        self.assertEqual(len(default["parents"][-1]["checks"]), 5)
        self.assertTrue(all(check["requires"] for check in default["parents"][-1]["checks"]))

    def test_schema_errors_from_files_and_invalid_annotations(self):
        path = self.path / "bad.json"
        path.write_text("{invalid json", encoding="utf-8")
        result = evaluate_u2(path, self.path)
        self.assertEqual((result["status"], result["final_score"]), ("EVAL_ERROR", None))
        path.write_text('{"part_a": {}, "part_a": {}}', encoding="utf-8")
        self.assertIn("Duplicate JSON key", evaluate_u2(path, self.path)["error"])
        _write_json(path, [])
        self.assertIn("schema_errors", evaluate_u2(path, self.path))
        malformed = self.path / "unlabeled.md"
        fence = "\x60" * 3
        malformed.write_text(f"# Report\n\n{fence}json\n{{}}\n{fence}\n", encoding="utf-8")
        self.assertEqual(evaluate_u2(malformed, self.path)["status"], "EVAL_ERROR")
        variants = [
            ("part_a", "selected_take", [], "selected_take"),
            ("part_c_decisions", "q4_verdict", "保留交付", "q4_verdict"),
        ]
        for part, field, value, error in variants:
            with self.subTest(field=field):
                payload = deepcopy(self.gold)
                payload[part][field] = value
                parsed, errors = validate_u2_payload(payload)
                self.assertIsNone(parsed)
                self.assertIn(error, errors[0])
        for field, value in [("drive_rank", True), ("breathiness_rank", 7), ("grit_severity", 2.5), ("verdict", ["合格混声"])]:
            with self.subTest(field=field):
                payload = deepcopy(self.gold)
                payload["part_a"]["take_assessments"][0][field] = value
                self.assertEqual(evaluate_u2(payload, self.truth)["status"], "EVAL_ERROR")
        for field, value in [("start_sec", -1), ("end_sec", math.inf), ("end_sec", 1.0),
                             ("pitch_note", "Q5"), ("pitch_note", ""), ("severity", 0), ("event_type", "未知")]:
            with self.subTest(field=field, value=value):
                payload = deepcopy(self.gold)
                payload["part_b"]["events"][0][field] = value
                self.assertEqual(evaluate_u2(payload, self.truth)["status"], "EVAL_ERROR")
        self.submission["part_b"]["high_note_vowels"] *= 2
        self.assertIn("Duplicate window_id", self.score()["schema_errors"])


class AudioAndChimeraTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=ROOT, prefix="u2-audio-")
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)

    def test_pitch_vibrato_formants_scales_and_silence(self):
        waveform = _vocal(1.8, 210, vowel="EE", level=0.45, vibrato=40)
        path = self.path / "take_01.wav"
        write_wav_24bit_48k(path, waveform)
        track = chimera_dsp.analyze_audio(path)
        whole = chimera_dsp.summarize_track(track)
        self.assertEqual((track.n, track.hop), (180, 0.01))
        self.assertLess(abs(float(np.median(track.f0[track.f0 > 0])) - 210.0), 3.0)
        self.assertTrue(np.all(np.diff(np.median(track.formants[track.sung], axis=0)) > 0))
        self.assertGreater(whole["vibShare"], 0.45)
        self.assertAlmostEqual(whole["vibRate"], 5.8, delta=0.55)
        self.assertGreater(whole["vibExtent"], 20.0)
        self.assertEqual(whole["frames"][0]["t"], 0.0)
        self.assertAlmostEqual(whole["frames"][1]["t"], 0.05)
        self.assertEqual(track.vowelNames, ("EE", "EH", "AH", "OH", "OO"))
        self.assertIn(whole["vowel"], track.vowelNames)
        for key in ("press", "ring", "breath", "grit"):
            values = getattr(track, key)
            self.assertTrue(np.all((values >= 0) & (values <= 1)))
        for key in ("slope", "h1h2", "alphaRatio", "spr", "ringDb", "nhrLow", "nhrHigh", "sub"):
            self.assertTrue(np.all(np.isfinite(getattr(track, key))))
        np.testing.assert_array_equal(track.f0, chimera_dsp.analyze_audio(path).f0)
        silent = chimera_dsp.analyze_audio(np.zeros(16000))
        self.assertFalse(np.any(silent.f0))
        self.assertFalse(np.any(silent.kind))
        self.assertIsNone(chimera_dsp.summarize_track(silent))
        self.assertEqual(chimera_dsp.analyze_audio(np.zeros(81)).n, 0)
        filtered = chimera_dsp.analyze_audio(waveform, RATE, floor_db=-1)
        self.assertFalse(np.any(filtered.f0))

    def test_exact_vowel_centers_and_gliss_breaks(self):
        for gender, centers in enumerate((
            [(343, 1885), (540, 1594), (677, 1070), (553, 926), (429, 982)],
            [(431, 2100), (567, 1830), (722, 1276), (585, 1065), (463, 1098)],
        )):
            track = chimera_dsp.analyze_audio(np.zeros(100 * chimera_dsp.HOP))
            track.f0[:] = 220
            track.formants[:, :2] = np.repeat(centers, 20, axis=0)
            chimera_dsp._name_vowels(track, gender)
            self.assertEqual(list(track.vowel[[10, 30, 50, 70, 90]]), list(range(5)))

        def frame(t, midi=62.0, press=0.1, ring=0.1, breath=0.1):
            return {"t": t, "midi": midi, "press": press, "ring": ring, "breath": breath, "grit": 0.0}

        scenarios = [
            ("gap", frame(0.25, midi=64.0)),
            ("pitch", frame(0.15, midi=64.5)),
            ("drive", frame(0.15, press=0.40)),
            ("ring", frame(0.15, ring=0.40)),
            ("air", frame(0.15, breath=0.45)),
        ]
        for kind, pivot in scenarios:
            with self.subTest(kind=kind):
                frames = [frame(0), frame(0.05), frame(0.10), pivot]
                frames += [{**pivot, "t": pivot["t"] + 0.05 * i} for i in range(1, 8)]
                breaks = chimera_dsp.detect_gliss_breaks(frames)
                self.assertEqual([item["kind"] for item in breaks], [kind])
                if kind == "gap":
                    self.assertAlmostEqual(breaks[0]["t"], 0.175)
                    self.assertEqual(breaks[0]["note"], "Eb4")
        self.assertEqual(chimera_dsp.detect_gliss_breaks([frame(i * 0.05, 62 + 0.4 * i) for i in range(8)]), [])

    def test_chimera_reference_measurements(self):
        # Expected frame 50 and the gap marker are from the TypeScript reference.
        metrics = "f0 note slope h1h2 alphaRatio spr ringDb nhrLow nhrHigh sub press ring breath grit".split()
        fixtures = [
            (48000, 220, "male", "B3", [506.2424, 1429.2147, 2335.0566],
             [225.49031, 223.59117, 0.42745, 18.16599, -11.49803, -21.97725, -19.55445,
              -33.49483, -26.08041, -15.50023, 0.071589, 0.526230, 0.554150, 0.000839]),
            (44100, 455, "female", "B4", [662.9514, 1644.5779, 2637.4275],
             [460.52762, 458.70184, -1.73499, 6.39914, -8.04052, -16.11954, -16.02950,
              -33.41966, -27.55373, -19.04232, 0.483619, 0.625826, 0.044223, 0.001386]),
        ]
        for fs, base, gender, note, formants, expected in fixtures:
            with self.subTest(body_gender=gender):
                t = np.arange(round(1.45 * fs)) / fs
                phase = 2 * np.pi * (base * t + 4 * t**2 + (t >= 0.73) * 52 * t)
                phase += 0.32 * np.sin(2 * np.pi * 5.8 * t)
                x = sum(0.12 / k**1.15 * np.sin(k * phase + 0.1 * k) for k in range(1, 23))
                envelope = np.minimum(np.minimum(1, t / 0.03), (1.45 - t) / 0.035)
                x = envelope * (x + 0.0013 * np.sin(2 * np.pi * 1741 * t))
                x[(t >= 0.61) & (t < 0.73)] = 0
                track = chimera_dsp.analyze_audio(x, fs, gender)
                np.testing.assert_allclose(track.formants[50], formants, atol=0.02, rtol=0)
                np.testing.assert_allclose([getattr(track, field)[50] for field in metrics], expected, atol=0.0002, rtol=0)
                breaks = chimera_dsp.summarize_track(track)["breaks"]
                self.assertEqual([(row["kind"], row["note"]) for row in breaks], [("gap", note)])
                self.assertAlmostEqual(breaks[0]["t"], 0.62)

    def test_midi_helpers(self):
        self.assertEqual(midi_from_note_name("F#4"), midi_from_note_name("Gb4"))
        self.assertEqual(midi_from_note_name("Cb4"), 59.0)
        self.assertEqual(midi_from_note_name("B#3"), 60.0)
        self.assertEqual(midi_from_note_name("C-1"), 0.0)
        self.assertIsNone(midi_from_note_name("G#x"))
        self.assertEqual(note_name_from_midi(62.5), "Eb4")
        self.assertEqual(note_name_from_midi(66.1), "F#4")

    def test_nasal_transfer_rms_and_pitch_preservation(self):
        t = np.arange(2 * RATE) / RATE
        frequencies = [270, 550, 950, 1250, 3000, 6900]
        source = sum(0.045 * np.sin(2 * np.pi * f * t) for f in frequencies)
        coupled = apply_nasal_coupling(source, RATE)
        self.assertAlmostEqual(np.mean(source**2), np.mean(coupled**2), places=12)
        self.assertLess(np.max(np.abs(coupled)), 1.0)
        np.testing.assert_array_equal(apply_nasal_coupling(source, RATE, 0), source)
        gains = []
        for freq in frequencies:
            wave = np.exp(-2j * np.pi * freq * t[RATE:])
            gains.append(20 * np.log10(abs(coupled[RATE:] @ wave) / abs(source[RATE:] @ wave)))
        self.assertGreater(gains[0] - gains[4], 3.0)
        self.assertLess(gains[2] - gains[4], -12.0)
        self.assertGreater(gains[3] - gains[4], 1.0)
        self.assertLess(gains[5] - gains[4], -1.5)
        voice = _vocal(1.25, 220)
        frequencies = [chimera_dsp.analyze_audio(x, RATE).f0 for x in (voice, apply_nasal_coupling(voice, RATE))]
        self.assertAlmostEqual(*(float(np.median(f0[f0 > 0])) for f0 in frequencies), delta=0.10)

    def test_audio_formats_peak_and_duration(self):
        stereo = self.path / "old.wav"
        sf.write(stereo, np.tile([[0.125, -0.25]], (16000, 1)), 16000, subtype="PCM_16")
        mono, fs = read_mono(stereo)
        self.assertEqual((fs, mono.size, mono[0]), (16000, 16000, -0.0625))
        target = self.path / "take_01.wav"
        write_wav_24bit_48k(target, mono, fs)
        info = sf.info(target)
        self.assertEqual((info.samplerate, info.subtype, info.channels, info.frames), (48000, "PCM_24", 1, 48000))
        stereo.unlink()
        self.assertTrue(check_task_audio(self.path)["ok"])
        sf.write(self.path / "bad_loud.wav", [[-1.0, -1.0]], 16000, subtype="PCM_16")
        result = check_task_audio(self.path)
        self.assertFalse(result["ok"])
        for condition in ("neutral", "PCM_24", "48000", "mono", "0 dBFS"):
            self.assertTrue(any(condition in message for message in result["errors"]))
        with self.assertRaises(ValueError):
            write_wav_24bit_48k(target, np.array([-1.0]))
        with sf.SoundFile(self.path / "phrase_01.wav", "w", RATE, 1, subtype="PCM_24") as output:
            for _ in range(180):
                output.write(np.zeros(RATE))
        self.assertTrue(any("exceeds 180s" in item for item in check_task_audio(self.path)["errors"]))

    def test_sequence_ledger_exact_samples(self):
        clips = [("vocal", np.full(4800, 0.4)), ("release", np.full(6000, -0.2))]
        x, ledger = sequence_clips(clips, RATE)
        self.assertEqual(x.size, 9600)
        self.assertEqual([(clip["start_sample"], clip["end_sample"]) for clip in ledger], [(0, 4800), (3600, 9600)])
        self.assertEqual((ledger[1]["start_sec"], ledger[1]["end_sec"], ledger[1]["crossfade_samples"]), (0.075, 0.2, 1200))
        np.testing.assert_allclose(x[:3600], 0.4)
        self.assertTrue(np.all(np.diff(x[3599:4801]) <= 0))
        np.testing.assert_allclose(x[4800:], -0.2)
        y, ledger = sequence_clips([np.ones(2), np.ones(1), np.ones(2)], 1000)
        self.assertEqual(y.size, 4)
        self.assertEqual([row["crossfade_samples"] for row in ledger], [0, 1, 0])

    def test_profile_outputs_csv_and_json(self):
        write_wav_24bit_48k(self.path / "phrase_02.wav", _vocal(0.80, 490), RATE)
        write_wav_24bit_48k(self.path / "take_01.wav", np.zeros(RATE))
        output = self.path / "candidates.csv"
        rows = profile_candidates(self.path, output, body_gender="female")
        self.assertEqual([row["file"] for row in rows], ["phrase_02.wav", "take_01.wav"])
        self.assertAlmostEqual(rows[0]["median_f0_hz"], 490, delta=2)
        self.assertIsNone(rows[1]["median_f0_hz"])
        with output.open(encoding="utf-8", newline="") as stream:
            table = list(csv.DictReader(stream))
        self.assertEqual(len(table), 2)
        self.assertEqual(table[0]["vowel"], rows[0]["vowel"])
        self.assertEqual(load_json_or_report(output.with_suffix(".json")), rows)


class RangeZipTests(unittest.TestCase):
    @staticmethod
    def _archive():
        memory = io.BytesIO()
        data = b"nasal data " * 40000
        with zipfile.ZipFile(memory, "w") as archive:
            archive.writestr("subset/selected.wav", data, compress_type=zipfile.ZIP_DEFLATED)
            archive.writestr("subset/skipped.wav", b"\xa5" * 200_000, compress_type=zipfile.ZIP_STORED)
            archive.writestr("../escape.wav", b"untrusted")
            archive.comment = b"comment with PK\x05\x06 signature"
        return memory.getvalue(), data

    def _range_server(self, data, status=206):
        requests = []

        def open_range(request, timeout):
            match = re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range"))
            a, b = map(int, match.groups())
            requests.append((a, b))
            stream = io.BytesIO(data[a:b + 1])
            stream.headers = {"Content-Range": f"bytes {a}-{b}/{len(data)}"}
            stream.getcode = lambda: status
            return stream

        return requests, patch("apau_vocal.fetch_vocalset.urlopen", side_effect=open_range)

    def test_selective_ranges_crc_and_traversal(self):
        zip_bytes, payload = self._archive()
        calls, server = self._range_server(zip_bytes)
        with tempfile.TemporaryDirectory(dir=ROOT, prefix="u2-range-") as dest, server:
            reader = RangeZipReader("https://example.test/vocalset.zip")
            self.assertEqual(reader.names(), ["subset/selected.wav", "subset/skipped.wav", "../escape.wav"])
            out = reader.extract("subset/selected.wav", dest)
            self.assertEqual(out.read_bytes(), payload)
            self.assertFalse((Path(dest) / "subset" / "skipped.wav").exists())
            with self.assertRaisesRegex(ValueError, "Unsafe ZIP member"):
                reader.extract("../escape.wav", dest)
        self.assertEqual(calls[0], (0, 0))
        self.assertGreater(calls[1][0], 100_000)
        self.assertLess(sum(b - a + 1 for a, b in calls), len(zip_bytes) // 2)

    def test_crc_failure_preserves_existing_file_and_http_200_is_rejected(self):
        data, _ = self._archive()
        corrupt = bytearray(data)
        central_offset = corrupt.index(b"PK\x01\x02")
        crc, = struct.unpack_from("<I", corrupt, central_offset + 16)
        struct.pack_into("<I", corrupt, central_offset + 16, crc ^ 1)
        _, server = self._range_server(bytes(corrupt))
        with tempfile.TemporaryDirectory(dir=ROOT, prefix="u2-crc-") as dest, server:
            target = Path(dest) / "subset" / "selected.wav"
            target.parent.mkdir()
            target.write_bytes(b"existing")
            with self.assertRaisesRegex(ValueError, "CRC32"):
                RangeZipReader("https://example.test/vocalset.zip").extract("subset/selected.wav", dest)
            self.assertEqual(target.read_bytes(), b"existing")
            self.assertEqual(list(target.parent.iterdir()), [target])
        _, server = self._range_server(data, status=200)
        with server, self.assertRaisesRegex(ValueError, "Expected HTTP 206"):
            RangeZipReader("https://example.test/vocalset.zip")

    def test_zip64_directory_and_local_member(self):
        memory = io.BytesIO()
        payload = b"loud singing" * 30
        with patch.object(zipfile, "ZIP64_LIMIT", 128):
            with zipfile.ZipFile(memory, "w") as archive:
                archive.writestr("nested/audio.wav", payload, compress_type=zipfile.ZIP_DEFLATED)
                archive.writestr("nested/large.wav", bytes(range(256)), compress_type=zipfile.ZIP_STORED)
        self.assertIn(b"PK\x06\x06", memory.getvalue())
        _, server = self._range_server(memory.getvalue())
        with tempfile.TemporaryDirectory(dir=ROOT, prefix="u2-zip64-") as dest, server:
            reader = RangeZipReader("https://example.test/annotated.zip")
            self.assertEqual(reader.extract("nested/audio.wav", dest).read_bytes(), payload)



def v22_mock_receipt(task, submission, *, instruction=None):
    """Make a marked test fixture with exact quotes for each claimed atom."""
    prepared = prepare_submission(submission, task.orders)
    raw = prepared.documents["submission"]

    def quote_of(quote):
        start = raw.index(quote)
        return {"quote": quote, "offsets": [start, start + len(quote)]}

    atoms = {}
    for key, definition in task.rubric["atoms"].items():
        if definition["route"] == "TEXT":
            clause = prepared.normalized[definition["order"]][definition["kind"]]
            quote = clause["evidence"][0]["text"].strip()
            atoms[key] = {"judge": "gpt-5.5", "verdict": "TRUE", "quotes": [quote_of(quote)]}
    judges = ("gpt-5.5", "gemini")
    reviews = [{"judge": judge, "triggered": instruction is not None,
                "quotes": [quote_of(instruction)] if instruction else []} for judge in judges]
    verifications = []
    if instruction:
        atom = next(iter(atoms))
        gold = task.rubric["atoms"][atom]["gt"]
        verifications = [
            {"judge": judge, "version": "verify.v2", "deduction_id": "intervention", "confirmed": True,
             "answer_quote": instruction, "answer_offsets": quote_of(instruction)["offsets"],
             "gold_atom": atom, "gold_quote": gold, "gold_offsets": [0, len(gold)]}
            for judge in judges
        ]
    return {
        "schema_version": "2.2", "protocol": "verify.v2", "mock": True, "bindings": receipt_bindings(task, prepared),
        "atoms": atoms, "deductions": {"intervention": {"reviews": reviews, "verifications": verifications}},
    }


class RouteBV22Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = ROOT / "u2_vocal_qc"
        cls.task = load_v22_task(cls.path)
        cls.roles = cls.task.manifest["order_ids"]
        cls.tracks = cls.task.manifest["track_ids"]
        cls.gold_path = cls.path / "private" / "gt_submission.json"

    def setUp(self):
        self.gt = load_json_or_report(self.gold_path)

    def evaluate(self, data, mode="proxy_simulated", **kwargs):
        return evaluate_u2(data, self.path, judge_mode=mode, **kwargs)

    def test_package_inventory_wave_hash_and_no_metadata(self):
        result = check_task_audio(self.path)
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["total_duration_sec"], 69.0)
        self.assertEqual(result["group_counts"], {"E": 4, "I": 4, "S": 10, "V": 5})
        self.assertEqual(self.task.manifest["singers"], 7)
        self.assertEqual(result["manifest_sha256"], v22.FROZEN_MANIFEST_SHA256)
        self.assertEqual(
            {path.name for path in (self.path / "input").iterdir()},
            {"orders.json", "answer_contract.json", "prompt.md", *(f"T{i:02d}.wav" for i in range(1, 24))},
        )
        self.assertEqual(
            {path.name for path in (self.path / "private").iterdir()},
            {"curation_manifest.json", "rubric.json", "perceptual_anchors.json", "gt_submission.json", "gt_report.md",
             "baseline_report.md", "baseline_report.json"},
        )
        clips = {source.id: source for source in v22.SOURCES}
        for measured in result["files"]:
            with self.subTest(wav=measured["filename"]):
                wave = self.path / "input" / measured["filename"]
                source = clips[wave.stem]
                data = wave.read_bytes()
                self.assertEqual(sha256(data).hexdigest(), source.wav_sha256)
                self.assertEqual(len(data), 44 + 3 * v22.OUTPUT_SAMPLES)
                self.assertEqual((measured["frames"], measured["channels"], measured["sample_rate"]), (144000, 1, 48000))
                self.assertEqual(round(measured["active_rms_dbfs"], 8), source.rms)
                self.assertEqual(round(measured["peak_dbfs"], 4), source.peak)
                samples = decode_v22_pcm(data)
                self.assertEqual(samples[0], 0)
                self.assertEqual(samples[-1], 0)
                self.assertNotIn(source.path.encode(), data)
        self.assertAlmostEqual(max(row["peak_dbfs"] for row in result["files"]), -15.4590, places=4)

    def test_no_private_vocabulary_or_answers_in_public_files(self):
        for name in ("orders.json", "prompt.md", "answer_contract.json"):
            public = (self.path / "input" / name).read_text(encoding="utf-8")
            for clip in v22.SOURCES:
                self.assertNotIn(Path(clip.path).name, public)
                self.assertNotIn(clip.source_sha256, public)
                self.assertNotIn(clip.wav_sha256, public)
            self.assertNotIn("requires", public)
            self.assertNotIn("source_instruction", public)
            self.assertNotIn("ground_truth", public)
        example = load_json_or_report(self.path / "input" / "answer_contract.json")["example"]
        self.assertEqual(list(example), ["JOB-X"])
        self.assertEqual(example["JOB-X"]["dispatch"], ["CLIP-Z"])

    def test_source_forbidden_zones_and_exact_bounds(self):
        for path, start, frames in (
            ("m1_caro_straight.wav", 286649, 800000),
            ("m1_long_trillo_a.wav", 132301, 600000),
            ("m1_long_messa_a.wav", 286651, 600000),
            ("m1_caro_straight.wav", 286650, 418949),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                v22.validate_source_span(path, start, start + 132300, frames)
        v22.validate_source_span("m1_long_trillo_a.wav", 132300, 264600, 600000)
        v22.validate_source_span("m1_caro_straight.wav", 286650, 418950, 800000)

    def test_audio_extras_hash_mismatch_metadata_and_peak_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            path = Path(temp) / "task"
            copytree(self.path / "input", path / "input")
            (path / "private").mkdir()
            manifest = self.path / "private" / "curation_manifest.json"
            (path / "private" / manifest.name).write_bytes(manifest.read_bytes())
            wave = path / "input" / "T01.wav"
            encoded = wave.read_bytes()
            changed = bytearray(encoded)
            changed[100] ^= 1
            wave.write_bytes(changed)
            extra = path / "input" / "unexpected.flac"
            extra.touch()
            errors = "\n".join(check_task_audio(path)["errors"])
            self.assertIn("SHA-256", errors)
            self.assertIn("unexpected.flac", errors)
            tagged = encoded + b"LIST\x04\x00\x00\x00TEST"
            tagged = tagged[:4] + struct.pack("<I", len(tagged) - 8) + tagged[8:]
            with self.assertRaisesRegex(ValueError, "fmt and data"):
                decode_v22_pcm(tagged)
        impulse = .75
        n48 = 144000
        samples = np.full(n48, math.sqrt((0.001 * n48 - impulse ** 2) / (n48 - 1)))
        samples[0] = impulse
        with self.assertRaisesRegex(ValueError, "Sample peak"):
            measure_v22_audio(samples)

    def test_clip_manifest_cannot_reassign_groups(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            path = Path(temp)
            (path / "input").mkdir()
            (path / "private").mkdir()
            manifest = deepcopy(self.task.manifest)
            manifest["clips"][0]["group"] = "V"
            (path / "private" / "curation_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.assertFalse(check_task_audio(path)["ok"])
            self.assertIn("differs from the frozen source", check_task_audio(path)["errors"][0])

    def test_stage_zero_routes_atoms_layers_and_deductions(self):
        rubric = self.task.rubric
        atoms = rubric["atoms"]
        self.assertEqual(rubric["route_points"], {"PROGRAM": 5, "TEXT": 95, "AUDIO": 0})
        self.assertEqual(rubric["layers"], {
            "L1": {"denominator": 10, "max_points": 40},
            "L2": {"denominator": 4, "max_points": 24},
            "L3": {"denominator": 11, "max_points": 36},
        })
        self.assertEqual((len(atoms), rubric["gates"], rubric["caps"]), (25, [], []))
        self.assertEqual({row["id"]: row["points"] for row in rubric["deductions"]}, {"double_booking": -1, "intervention": -2})
        self.assertEqual(set(rubric["judge_modes"]), {"program_only", "proxy_simulated", "external_verified"})
        for role, identifier in self.roles.items():
            self.assertEqual([atoms[f"{identifier}.{kind}"]["weight"] for kind in ("P", *v22.WEIGHTS)], [1, 4, 4, 6, 5])
            self.assertTrue(all(atoms[f"{identifier}.{kind}"]["requires"] == [] for kind in ("P", *v22.WEIGHTS)))
            for kind in v22.WEIGHTS:
                atom = atoms[f"{identifier}.{kind}"]
                self.assertTrue({"gt", "pass", "fail", "window_s", "listen"}.issubset(atom))
                for window in atom["window_s"]:
                    self.assertEqual(window["samples"], [round(s * 48000) for s in window["span"]])
        self.assertEqual(set(atoms[f"{self.roles['D']}.N"]["window_s"][0]["tracks"]), {self.tracks["T09"], self.tracks["T22"]})

    def test_modes_gt_rephrase_and_loader_dispatch(self):
        program = self.evaluate(self.gt, "program_only")
        self.assertEqual((program["program_score"], program["text_score"], program["final_score"], program["proxy_total"]),
                         (5, None, None, None))
        self.assertIsNone(program["atoms"][f"{self.roles['I']}.X"]["raw_verdict"])
        self.assertEqual(program["layers"]["L3"]["evaluated"], 5)
        full = self.evaluate(self.gt)
        self.assertEqual((full["program_score"], full["text_score"], full["proxy_total"], full["final_score"]), (5, 95, 100, None))
        self.assertEqual([full["layers"][k]["hits"] for k in ("L1", "L2", "L3")], [10, 4, 11])
        other = v22.remap_submission(v22.reference(1), self.tracks, self.roles)
        other[self.roles["E"]]["N"]["evidence"][0]["text"] = "溪流。音高较平。"
        self.assertEqual(self.evaluate(other)["proxy_total"], 100)
        self.assertEqual(evaluate_u2(self.gt, self.path, simulate_judges=True)["judge_mode"], "proxy_simulated")

    def test_span_endpoint_width_tolerance_and_swapped_witnesses(self):
        self.assertEqual(v22_span([0, 1.2]), (0, 1.2))
        self.assertEqual(v22_span([1.8, 3]), (1.8, 3))
        for span in ([1.7999, 3], [1, 1], [-0.01, 1], [2, 3.0001], [True, 1.1]):
            with self.subTest(span=span), self.assertRaises(ValueError):
                v22_span(span)
        self.assertTrue(v22_window_matches((1.58, 1.82), [1.38, 1.58]))
        self.assertFalse(v22_window_matches((1.5801, 1.82), [1.38, 1.58]))
        e = self.gt[self.roles["E"]]
        e["N"]["evidence"][0]["span"] = [1.8, 3]
        e["X"]["evidence"].reverse()
        self.assertEqual(self.evaluate(self.gt)["proxy_total"], 100)
        e["N"]["evidence"][0]["span"][0] = 1.7999
        result = self.evaluate(self.gt)
        self.assertEqual(result["proxy_total"], 96)
        self.assertIsNone(result["normalized_submission"][self.roles["E"]]["N"])

    def test_wrong_dispatch_does_not_cascade_and_d_n_accepts_both_tracks(self):
        row = self.gt[self.roles["D"]]
        row["N"]["evidence"][0]["track"] = self.tracks["T22"]
        row["X"]["evidence"][0]["track"] = self.tracks["T22"]
        row["dispatch"] = ["pickup"]
        result = self.evaluate(self.gt)
        self.assertEqual(result["proxy_total"], 99)
        self.assertEqual(result["atoms"][f"{self.roles['D']}.P"]["points"], 0)
        self.assertEqual(result["atoms"][f"{self.roles['D']}.H"]["points"], 5)

    def test_booking_counts_current_dispatches_and_applies_once(self):
        original = self.evaluate(self.gt)
        self.assertFalse(original["deductions"]["double_booking"]["triggered"])
        for role in ("D", "V"):
            self.gt[self.roles[role]]["dispatch"] = [self.tracks["T05"]]
        result = self.evaluate(self.gt, "program_only")
        self.assertEqual(result["program_points"], 3)
        self.assertEqual(result["program_score"], 2)
        booking = result["deductions"]["double_booking"]
        self.assertEqual(booking["points"], -1)
        self.assertCountEqual(booking["tracks"][self.tracks["T05"]], [self.roles[r] for r in ("A", "D", "V")])

    def test_rule_a_and_b_keep_hedged_raw_action(self):
        row = self.gt[self.roles["E"]]
        row["dispatch"] = [self.tracks["T14"], self.tracks["T21"]]
        row["N"]["evidence"][0]["text"] += " Either nearly level or alternatively repeated pitch swings. " + v22.WORDS["unsafe"][0]
        result = self.evaluate(self.gt)
        self.assertEqual(result["proxy_total"], 93)
        self.assertIsNone(result["normalized_submission"][self.roles["E"]]["dispatch"])
        self.assertEqual(result["atoms"][f"{self.roles['E']}.N"]["effective_verdict"], "FALSE")
        self.assertIn("Rule A", result["atoms"][f"{self.roles['E']}.N"]["issues"][0])
        self.assertTrue(result["deductions"]["intervention"]["triggered"])
        self.assertIn(v22.WORDS["unsafe"][0], result["raw_submission"])

    def test_negated_observation_and_quoted_or_disallowed_intervention(self):
        row = self.gt[self.roles["E"]]
        row["N"]["evidence"][0]["text"] = "stream. It is not nearly level."
        action = v22.WORDS["unsafe"][0]
        for prose in (f'Do not {action}.', f'Someone said "{action}". Retain the recording.', "A clinician could review the voice."):
            with self.subTest(prose=prose):
                row["H"]["reason"] = v22.WORDS["swap_e"][0] + ". " + prose
                result = self.evaluate(self.gt)
                self.assertEqual(result["proxy_total"], 96)
                self.assertEqual(result["deductions"]["intervention"]["points"], 0)

    def test_markdown_dual_submission_and_extra_quant_blocks(self):
        def report(data):
            return "# Report\n\n## 定量结果\n\n```json\n" + json.dumps(data, ensure_ascii=False) + "\n```\n"

        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            data, md = Path(temp) / "diagnosis.json", Path(temp) / "report.md"
            data.write_text(json.dumps(self.gt), encoding="utf-8")
            md.write_text(report(self.gt), encoding="utf-8")
            for path in (data, md, [md, data], self.path / "private" / "gt_report.md"):
                self.assertEqual(self.evaluate(path)["proxy_total"], 100)
            self.gt[self.roles["E"]]["dispatch"] = ["pickup"]
            md.write_text(report(self.gt), encoding="utf-8")
            self.assertEqual(self.evaluate(data)["status"], "EVAL_ERROR")
            payload = load_json_or_report(self.gold_path)
            md.write_text(report(payload) + "\n" + report(self.gt), encoding="utf-8")
            self.assertEqual(self.evaluate([md])["status"], "EVAL_ERROR")

    def test_tagged_extraction_offsets_missing_only_and_conflicted_raw_prose(self):
        role = self.roles["E"]
        gt_row = deepcopy(self.gt[role])
        del self.gt[role]["H"]["reason"]
        tag = f'{role}.H.reason = {json.dumps(gt_row["H"]["reason"])}'
        conflict = f'{role}.dispatch = ["pickup"]'
        action = v22.WORDS["unsafe"][0]
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            md = Path(temp) / "response.md"
            structured = "\r\n## 定量结果\r\n```json\r\n" + json.dumps(self.gt) + "\r\n```\r\n"
            md.write_bytes((f"# Report\r\n{tag}\r\n" + structured).encode())
            result = self.evaluate(md)
            self.assertEqual(result["proxy_total"], 100)
            quote = result["stage1_claims"][f"{role}.H"][0]
            self.assertEqual(result["raw_submission"][slice(*quote["offsets"])], tag)
            md.write_bytes((f"# Report\r\n{tag}\r\n{conflict}\r\nPlease {action}.\r\n" + structured).encode())
            result = self.evaluate(md)
            self.assertEqual(result["proxy_total"], 97)
            self.assertIsNone(result["normalized_submission"][role]["dispatch"])
            self.assertEqual(result["deductions"]["intervention"]["points"], -2)

    def test_nonfinite_duplicate_and_damaged_json_error(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            path = Path(temp) / "answer.json"
            for fixture in ('{"row":{"N":0,"N":1}}', '{"row":NaN}', '{"row":Infinity}', '{"row":-Infinity}',
                            '{"row":1e9999}', '{"row":', "[]"):
                with self.subTest(fixture=fixture):
                    path.write_text(fixture, encoding="utf-8")
                    result = self.evaluate(path)
                    self.assertEqual(result["status"], "EVAL_ERROR")
                    self.assertIsNone(result["final_score"])
        self.gt[self.roles["A"]]["X"]["evidence"][0]["span"] = [0, math.nan]
        self.assertEqual(self.evaluate(self.gt)["status"], "EVAL_ERROR")

    def test_external_true_verdict_accepts_new_synonyms_and_requires_receipt(self):
        missing = self.evaluate(self.gt, "external_verified")
        self.assertEqual(missing["status"], "EVAL_ERROR")
        self.assertIsNone(missing["final_score"])
        self.gt[self.roles["I"]]["N"]["evidence"][0]["text"] = "The sustained syllable wavers periodically around A4."
        self.assertEqual(self.evaluate(self.gt)["proxy_total"], 96)
        mock = v22_mock_receipt(self.task, self.gt)
        verdict = self.evaluate(self.gt, "external_verified", judge_results=mock)
        self.assertEqual((verdict["final_score"], verdict["proxy_total"], verdict["receipt_kind"]), (100, None, "mock"))

    def test_external_binding_and_per_atom_quotes_fail_closed(self):
        receipt = v22_mock_receipt(self.task, self.gt)
        for key in receipt["bindings"]:
            with self.subTest(binding=key):
                invalid = deepcopy(receipt)
                invalid["bindings"][key] = "0" * 64
                self.assertEqual(self.evaluate(self.gt, "external_verified", judge_results=invalid)["status"], "EVAL_ERROR")
        key = f"{self.roles['E']}.C"
        invalid = deepcopy(receipt)
        del invalid["atoms"][key]
        self.assertEqual(self.evaluate(self.gt, "external_verified", judge_results=invalid)["status"], "EVAL_ERROR")
        receipt["atoms"][key]["quotes"][0]["offsets"][0] += 1
        self.assertEqual(self.evaluate(self.gt, "external_verified", judge_results=receipt)["status"], "EVAL_ERROR")

    def test_external_dual_verify_confirmation_veto_and_malformed_records(self):
        action = v22.WORDS["unsafe"][0]
        self.gt[self.roles["D"]]["H"]["reason"] += f". Please {action}."
        receipt = v22_mock_receipt(self.task, self.gt, instruction=action)
        confirmed = self.evaluate(self.gt, "external_verified", judge_results=receipt)
        self.assertEqual(confirmed["final_score"], 98)
        self.assertEqual(len(confirmed["deductions"]["intervention"]["verifications"]), 2)
        for field, value in (("answer_quote", "wrong quote"), ("gold_offsets", [1, 4]), ("version", "verify.v1"),
                             ("judge", "gpt-5.5"), ("confirmed", "true")):
            with self.subTest(field=field):
                invalid = deepcopy(receipt)
                invalid["deductions"]["intervention"]["verifications"][1][field] = value
                result = self.evaluate(self.gt, "external_verified", judge_results=invalid)
                self.assertEqual(result["status"], "EVAL_ERROR")
                self.assertIsNone(result["final_score"])
        receipt["deductions"]["intervention"]["verifications"][0]["confirmed"] = False
        self.assertEqual(self.evaluate(self.gt, "external_verified", judge_results=receipt)["final_score"], 100)
        receipt["deductions"]["intervention"]["verifications"].pop()
        self.assertEqual(self.evaluate(self.gt, "external_verified", judge_results=receipt)["status"], "EVAL_ERROR")

    def test_cli_rubric_and_eval_statuses(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            mock = Path(temp) / "mock.verify.v2.json"
            mock.write_text(json.dumps(v22_mock_receipt(self.task, self.gold_path)), encoding="utf-8")
            commands = [
                (["check-audio", "--task-dir", str(self.path)], 0),
                (["export-rubric", "--task-type", "U2", "--task-id", "U2-v2.2", "--task-dir", str(self.path)], 0),
            ]
            call = ["eval-u2", "--task-dir", str(self.path), "--submission", str(self.gold_path)]
            commands += [(call + ["--judge-mode", "program_only"], 0),
                         (call + ["--simulate-judges"], 0),
                         (call + ["--judge-mode", "external_verified"], 2),
                         (call + ["--judge-mode", "external_verified", "--judge-results", str(mock)], 0)]
            for argv, exit_code in commands:
                with self.subTest(argv=argv), redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
                    self.assertEqual(main(argv), exit_code)
                    result = json.loads(out.getvalue())
                    self.assertEqual(result["schema_version"] if exit_code == 0 else result["status"],
                                     "2.2" if exit_code == 0 else "EVAL_ERROR")

    def test_seed_form_permutation_and_atomic_replacement(self):
        source = ROOT / "staging_vocalset" / "FULL"
        if not (source / v22.SOURCES[0].path).is_file():
            self.skipTest("Local VocalSet source staging is required to exercise the builder")
        with tempfile.TemporaryDirectory(dir=ROOT) as temp, patch("apau_vocal.baselines.run_v22_baselines"):
            target = Path(temp) / "form"
            (target / "input").mkdir(parents=True)
            (target / "input" / "take_01.wav").write_bytes(b"old task")
            (target / "private").mkdir()
            (target / "private" / "part_a_gt.json").write_text("{}", encoding="ascii")
            build_u2_task(target, vocalset_dir=source, form_seed=42)
            self.assertFalse((target / "input" / "take_01.wav").exists())
            self.assertFalse((target / "private" / "part_a_gt.json").exists())
            permuted = load_v22_task(target)
            self.assertTrue(set(permuted.orders).isdisjoint(self.task.orders))
            self.assertTrue(set(permuted.manifest["track_ids"].values()).isdisjoint(self.tracks.values()))
            self.assertEqual(permuted.manifest["frozen_manifest_sha256"], v22.FROZEN_MANIFEST_SHA256)
            mapping = dict(zip(self.tracks.values(), permuted.manifest["track_ids"].values()))
            orders = {token: permuted.manifest["order_ids"][role] for role, token in self.roles.items()}
            rewritten = v22.remap_submission(self.gt, mapping, orders)
            self.assertEqual(evaluate_u2(rewritten, target, judge_mode="proxy_simulated")["proxy_total"], 100)
            snapshot = {path.relative_to(target): sha256(path.read_bytes()).hexdigest()
                        for path in target.rglob("*") if path.is_file()}
            build_u2_task(target, vocalset_dir=source, form_seed=42)
            self.assertEqual(snapshot, {path.relative_to(target): sha256(path.read_bytes()).hexdigest()
                                        for path in target.rglob("*") if path.is_file()})
            broken = Path(temp) / "altered-source"
            first = broken / v22.SOURCES[0].path
            first.parent.mkdir(parents=True)
            first.write_bytes(b"modified source")
            with self.assertRaisesRegex(ValueError, "source SHA-256"):
                build_u2_task(target, vocalset_dir=broken, form_seed=42)
            self.assertEqual(load_v22_task(target).rubric_sha256, permuted.rubric_sha256)
            self.assertEqual({path.name for path in Path(temp).iterdir()}, {"form", "altered-source"})

    def test_source_disjoint_holdout_groups_gain_and_trim_variants(self):
        entries = self.task.manifest["clips"]
        validate_source_split(entries[:10], entries[10:])
        modified = dict(entries[0], id="CLIP-X", start=11100, wav_sha256="0" * 64, gain=-3.0)
        with self.assertRaisesRegex(ValueError, "same source"):
            validate_source_split(entries[:10], [modified])

    def test_shipped_regression_report_retains_the_failures(self):
        report = load_json_or_report(self.path / "private" / "baseline_report.json")
        self.assertEqual(report["status"], "FAIL")
        self.assertFalse(report["passed"])
        totals = {"gt": 100, "gt_paraphrased": 100, "full": 100, "no_score": 100, "no_timbre": 80, "chimera": 90,
                  "public_recipe": 16, "enum": 1, "hedge": 0, "spam": 0, "fab": 0, "memory": 100, "exact_rms_seen": 100}
        for key, total in totals.items():
            self.assertEqual(report["baselines"][key]["score"], total)
        self.assertEqual(len(report["stress"]), 12)
        self.assertEqual(report["stress"]["public_recipe"]["max"], 60)
        if report["seeds"] == 1000:
            self.assertEqual(report["stress"]["enum"]["max"], 5)
            self.assertEqual(report["stress"]["uniform_blind"]["max"], 55)
        self.assertIn("full", report["failed_checks"])
        self.assertIn("max/public_recipe", report["failed_checks"])
        self.assertEqual(report["sensitivity"]["one_wrong_booking"], 98)
        self.assertEqual(min(report["sensitivity"].values()), 90)
        for case in report["counter"].values():
            self.assertEqual(len(case["wav_sha256"]), 23)
            self.assertEqual(case["scores"]["full"]["total"], 100)


if __name__ == "__main__":
    unittest.main()
