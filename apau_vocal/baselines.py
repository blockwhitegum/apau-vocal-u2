"""Generate and score U2 reference, acoustic, blind, spam and hedging submissions."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

from . import chimera_dsp
from . import v22_attacks as attack
from . import v22_spec as v22
from .audio_ops import decode_v22_pcm
from .eval_u2 import evaluate_u2
from .schemas import (
    EVENT_TYPES,
    TAKE_IDS,
    TRACK_IDS,
    Event,
    U2GroundTruth,
    load_json_or_report,
    load_u2_ground_truth,
    load_v22_task,
    task_schema_version,
    v22_asset,
)
from .v22_baselines import run_v22_baselines


def build_gt_submission(task_dir: str | Path | U2GroundTruth) -> dict:
    """Project only the answer-contract fields from the private reference."""
    if not isinstance(task_dir, U2GroundTruth) and task_schema_version(task_dir) == v22.SCHEMA_VERSION:
        task = load_v22_task(task_dir)
        return load_json_or_report(v22_asset(task.root, "private/gt_submission.json"))
    truth = task_dir if isinstance(task_dir, U2GroundTruth) else load_u2_ground_truth(task_dir)
    return {
        "part_a": {
            "selected_take": truth.part_a.selected_take,
            "take_assessments": [asdict(take) for take in truth.part_a.take_assessments],
        },
        "part_b": {
            "events": [{field.name: getattr(event, field.name) for field in fields(Event)} for event in truth.events],
            "high_note_vowels": [asdict(vowel) for vowel in truth.vowels],
        },
        "part_c_decisions": {f"{anchor.anchor_id}_verdict": anchor.verdict for anchor in truth.anchors},
    }


def build_blind_baseline(task_dir: str | Path | None = None) -> dict:
    """Guess one take from the public numbered roster, abstaining on acoustic annotations."""
    return {
        "part_a": {"selected_take": TAKE_IDS[0], "take_assessments": []},
        "part_b": {"events": [], "high_note_vowels": []},
        "part_c_decisions": {
            f"q{i}_verdict": "以LPC为准" if i == 4 else "保留交付" for i in range(1, 6)
        },
    }


def _event(track: str, start: float, end: float, kind: str, evidence: str, note: str = "", severity: int = 3) -> dict:
    return {
        "track_id": track, "start_sec": start, "end_sec": end, "event_type": kind,
        "pitch_note": note, "severity": severity, "evidence": evidence,
    }


def build_spam_fp_baseline(task_dir: str | Path | None = None) -> dict:
    """Cover the public phrase time range with a grid, putting one event type at each grid point."""
    submission = build_blind_baseline()
    kinds = sorted(EVENT_TYPES)
    for track in TRACK_IDS:
        for i in range(112):
            start = i / 4.0
            kind = kinds[i % len(kinds)]
            submission["part_b"]["events"].append(_event(
                track, start, start + 0.24, kind, "固定时序网格",
                "G4" if kind == "换声断层" else "",
            ))
    return submission


def build_hedge_baseline(task_dir: str | Path | None = None) -> dict:
    """Stack conflicting types at the same time and predict events covering entire phrases."""
    submission = build_blind_baseline()
    for track in TRACK_IDS:
        spans = [(i / 2.0, i / 2.0 + 0.35) for i in range(56)] + [(0.0, 28.0)]
        for start, end in spans:
            submission["part_b"]["events"].extend(
                _event(track, start, end, kind, "同窗多标签下注", "G4" if kind == "换声断层" else "")
                for kind in sorted(EVENT_TYPES)
            )
    return submission


def _input_file(input_dir: Path, name: str) -> Path:
    file = input_dir / name
    if not file.resolve().is_relative_to(input_dir):
        raise ValueError(f"Public input points outside input/: {name}")
    return file


def _take_verdict(summary: dict) -> tuple[str, str]:
    if summary.get("maxGritStreak", 0.0) >= 0.18 or summary.get("grit", 0.0) >= 0.58:
        return "声带挤卡", "必须重录"
    if any(item["kind"] in {"gap", "pitch"} for item in summary.get("breaks", [])):
        return "换声断层", "必须重录"
    if summary.get("breath", 0.0) >= 0.42:
        return "漏气假声", "必须重录"
    if summary.get("press", 0.0) < 0.30 and summary.get("ring", 0.0) < 0.40:
        return "支撑不足偏虚", "必须重录"
    return "合格混声", "保留交付"


def _runs(mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.diff(mask, prepend=False, append=False)).reshape(-1, 2)


def _severity(scale: float) -> int:
    return 1 + math.floor(4 * scale + 0.5)


def _phrase_events(track_id: str, track: chimera_dsp.VoiceTrack) -> list[dict]:
    events = []
    summary = chimera_dsp.summarize_track(track)
    if summary is not None:
        offset = np.flatnonzero(track.sung)[0] * track.hop
        for item in summary["breaks"]:
            center = item["t"] + offset
            events.append(_event(
                track_id, max(0.0, center - 0.075), min(track.duration, center + 0.075),
                "换声断层", item["detail"], item["note"],
            ))
    pitch_ratio = np.divide(track.f0, track.note, where=track.note > 0, out=np.ones_like(track.f0))
    pitch_error = np.abs(12 * np.log2(np.where(pitch_ratio > 0, pitch_ratio, 1.0)))
    for kind, scale, threshold, label in (
        ("声带挤卡", track.grit, 0.58, "Grit"),
        ("气息塌陷漏气", track.breath, 0.42, "Air"),
        ("音准失稳", pitch_error, 0.75, "偏离中心音高（半音）"),
    ):
        for a, b in _runs((scale >= threshold) & (track.f0 > 0)):
            if (b - a) * track.hop >= 0.15:
                events.append(_event(track_id, a * track.hop, b * track.hop, kind, f"{label} 连续超过 {threshold}"))
    return sorted(events, key=lambda event: event["start_sec"])


def _vowel_predictions(input_dir: Path, track: chimera_dsp.VoiceTrack) -> list[dict]:
    path = _input_file(input_dir, "high_note_windows.json")
    if path.is_file():
        windows = load_json_or_report(path)
        if isinstance(windows, dict):
            windows = windows["windows"]
    else:
        runs = sorted(_runs(track.sung & (track.f0 > 400)), key=lambda span: span[1] - span[0], reverse=True)
        windows = [
            {"window_id": f"hv_{i:02d}", "start_sec": a * track.hop, "end_sec": b * track.hop}
            for i, (a, b) in enumerate(sorted(runs[:3], key=lambda span: span[0]), 1)
        ]
    predictions = []
    for window in windows:
        a = max(0, math.ceil(float(window["start_sec"]) / track.hop - 1e-9))
        b = max(a, math.ceil(float(window["end_sec"]) / track.hop - 1e-9))
        votes = Counter(track.vowelNames[v] for v in track.vowel[a:b] if v < len(track.vowelNames))
        if votes:
            predictions.append({
                "track_id": "phrase_02", "window_id": window["window_id"],
                "perceived_vowel": votes.most_common(1)[0][0], "lpc_trap_note": "Burg LPC F1/F2 最近元音",
            })
    return predictions


def build_chimera_dsp_baseline(task_dir: str | Path, body_gender: str = "male") -> dict:
    """Build a diagnosis using only public WAVs and optional public window times."""
    root = Path(task_dir)
    input_dir = root.resolve() / "input"
    if input_dir.resolve() != input_dir:
        raise ValueError("input/ must be inside the task directory")
    orders_path = input_dir / "orders.json"
    if orders_path.is_file():
        data = load_json_or_report(orders_path)
        if data.get("schema_version") == v22.SCHEMA_VERSION:
            orders = {row["id"]: row for row in data["orders"]}
            roles = attack.public_roles(orders)
            groups = attack.public_groups(orders, roles)
            tracks = {key: decode_v22_pcm(_input_file(input_dir, f"{key}.wav").read_bytes()) for key in groups}
            records, readings = attack.native_records(tracks, groups)
            return v22.remap_submission(attack.plan(records, groups, readings, "chimera"), {}, roles)
    summaries = {}
    quality = {}
    for take_id in TAKE_IDS:
        track = chimera_dsp.analyze_audio(_input_file(input_dir, f"{take_id}.wav"), body_gender=body_gender)
        summary = chimera_dsp.summarize_track(track)
        data = summary or {"press": 0.0, "ring": 0.0, "breath": 0.0, "grit": 0.0, "breaks": []}
        summaries[take_id] = data
        stability = sum(item["kind"] in {"gap", "pitch"} for item in data["breaks"])
        quality[take_id] = (
            0.6 * data["press"] + 0.35 * data["ring"] - 0.45 * data["grit"] - 0.4 * data["breath"]
            - 0.12 * stability + 0.1 * (data["seconds"] / track.duration) if summary else -math.inf
        )

    def ranks(measure: str) -> dict[str, int]:
        values = [data[measure] for data in summaries.values()]
        return {take_id: 1 + sum(value > data[measure] for value in values) for take_id, data in summaries.items()}

    drive, breath = ranks("press"), ranks("breath")
    assessments = []
    for take_id, data in summaries.items():
        verdict, disposition = _take_verdict(data)
        measurements = " · ".join(f"{key} {data[key]:.2f}" for key in ("press", "ring", "breath", "grit"))
        assessments.append({
            "take_id": take_id, "verdict": verdict, "disposition": disposition,
            "drive_rank": drive[take_id], "breathiness_rank": breath[take_id],
            "grit_severity": _severity(data["grit"]), "evidence": measurements,
        })
    phrase = chimera_dsp.analyze_audio(_input_file(input_dir, "phrase_01.wav"), body_gender=body_gender)
    highs = chimera_dsp.analyze_audio(_input_file(input_dir, "phrase_02.wav"), body_gender="female")
    decisions = {
        "q1_verdict": "必须重录", "q2_verdict": "必须重录", "q3_verdict": "后期可修",
        "q4_verdict": "以LPC为准", "q5_verdict": "后期可修",
    }
    return {
        "part_a": {"selected_take": max(quality, key=quality.get), "take_assessments": assessments},
        "part_b": {
            "events": _phrase_events("phrase_01", phrase) + _phrase_events("phrase_02", highs),
            "high_note_vowels": _vowel_predictions(input_dir, highs),
        },
        "part_c_decisions": decisions,
    }


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_all_baselines(
    task_dir: str | Path, work_dir: str | Path, report_md: str | Path, *,
    seeds: int = 100, judge_mode: str = "proxy_simulated",
) -> dict:
    """Run the baseline suite for the task's schema and write Markdown and JSON reports."""
    if judge_mode != "proxy_simulated":
        raise ValueError("Baseline regression requires proxy_simulated judging")
    task, work, report = Path(task_dir), Path(work_dir), Path(report_md)
    if task_schema_version(task) == v22.SCHEMA_VERSION:
        return run_v22_baselines(task, work, report, seeds=seeds)
    gt = load_u2_ground_truth(task)
    work.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    builders = (
        ("gt", build_gt_submission, gt, "=", 100.0),
        ("chimera_dsp", build_chimera_dsp_baseline, task, "<=", 45.0),
        ("blind", build_blind_baseline, task, "<=", 15.0),
        ("spam_fp", build_spam_fp_baseline, task, "<=", 10.0),
        ("hedge", build_hedge_baseline, task, "<=", 10.0),
    )
    results = {}
    for name, build, source, comparison, threshold in builders:
        path = work / f"{name}.json"
        try:
            _write_json(path, build(source))
            result = evaluate_u2(path, gt, simulate_judges=True)
        except (OSError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            result = {"status": "EVAL_ERROR", "error": str(exc), "final_score": None}
        score = result["final_score"]
        passed = score is not None and (score == threshold if comparison == "=" else score <= threshold)
        results[name] = {
            "comparison": comparison, "redline": threshold, "score": score,
            "passed": passed, "submission": str(path), "evaluation": result,
        }
    passed = all(item["passed"] for item in results.values())
    output = {"status": "OK" if passed else "FAIL", "passed": passed, "baselines": results}
    lines = [
        "# U2 baseline results", "", "| Baseline | Score | Redline | Result |", "| --- | ---: | ---: | --- |",
    ]
    for name, item in results.items():
        redline = f'{item["comparison"]} {item["redline"]:.2f}'
        score = f'{item["score"]:.2f}' if item["score"] is not None else "EVAL_ERROR"
        lines.append(f"| {name} | {score} | {redline} | {'PASS' if item['passed'] else 'FAIL'} |")
    for name, item in results.items():
        result = item["evaluation"]
        if result["status"] != "OK":
            error = result.get("error") or "; ".join(result.get("schema_errors", []))
            lines.extend(("", f"- **{name}** {error}"))
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _write_json(report.with_suffix(".json"), output)
    return output
