"""100-point U2 scoring and deferred TEXT judge checks."""

from __future__ import annotations

import csv
import math
import operator
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from scipy.stats import kendalltau

from . import v22_spec as v22
from .schemas import (
    CAPS,
    CHECK_POINTS,
    DEDUCTION_CAP,
    DEDUCTIONS,
    EVENT_POINT_TYPES,
    GATE_ID,
    Decoy,
    Event,
    GroundTruthEvent,
    U2GroundTruth,
    U2Payload,
    load_json_or_report,
    load_u2_ground_truth,
    load_v22_task,
    midi_from_note_name,
    task_schema_version,
    validate_u2_payload,
)
from .v22_eval import evaluate_v22

_EPSILON = 1e-9  # Roundoff at a decimal annotation boundary.


def _overlap(a: Event, b: Event) -> tuple[float, float]:
    intersection = max(0.0, min(a.end_sec, b.end_sec) - max(a.start_sec, b.start_sec))
    union = max(a.end_sec, b.end_sec) - min(a.start_sec, b.start_sec)
    return intersection, intersection / union if union else 0.0


def _match_quality(pred: Event, gt: Event) -> float | None:
    if pred.track_id != gt.track_id or pred.event_type != gt.event_type:
        return None
    if gt.event_type in EVENT_POINT_TYPES:
        distance = min(abs(pred.center - gt.center), abs(pred.start_sec - gt.start_sec))
        if pred.duration <= 1.5 + _EPSILON and distance <= 0.25 + _EPSILON:
            return max(0.0, 1.0 - distance / 0.25)
        return None
    intersection, iou = _overlap(pred, gt)
    if iou >= 0.40 - _EPSILON:
        return iou
    if gt.duration > 0:
        core = intersection / gt.duration
        if core >= 0.60 - _EPSILON and pred.duration / gt.duration <= 2.5 + _EPSILON:
            return 0.40 + 0.30 * core
    return None


def _disqualified(events: list[Event]) -> set[int]:
    hedged = {i for i, event in enumerate(events) if event.duration > 10.0 + _EPSILON}
    ordered = sorted(enumerate(events), key=lambda pair: (pair[1].track_id, pair[1].start_sec))
    for i, (a_index, a) in enumerate(ordered):
        for j in range(i + 1, len(ordered)):
            b_index, b = ordered[j]
            if a.track_id != b.track_id or b.start_sec - a.end_sec > 0.12 + _EPSILON:
                break
            if a.event_type == b.event_type:
                continue
            short = max(a.duration, b.duration) <= 0.5 + _EPSILON
            if _overlap(a, b)[1] >= 0.60 - _EPSILON or (short and abs(a.center - b.center) <= 0.12 + _EPSILON):
                hedged.update((a_index, b_index))
    return hedged


def _match_events(events: list[Event], truth: list[GroundTruthEvent], excluded: set[int]) -> dict[int, int]:
    candidates = []
    for pi, pred in enumerate(events):
        if pi in excluded:
            continue
        for gi, gt in enumerate(truth):
            quality = _match_quality(pred, gt)
            if quality is not None:
                candidates.append((-quality, pi, gi))
    matches: dict[int, int] = {}
    used = set()
    for _, pi, gi in sorted(candidates):
        if gi not in matches and pi not in used:
            matches[gi] = pi
            used.add(pi)
    return matches


def _optional_match(pred: Event, option: Event) -> bool:
    if not option.track_id:
        option = replace(option, track_id=pred.track_id)
    return _match_quality(pred, option) is not None


def _in_decoy(pred: Event, decoy: Decoy) -> bool:
    if pred.track_id != decoy.track_id:
        return False
    if pred.duration == 0:
        return decoy.start_sec <= pred.start_sec <= decoy.end_sec
    return min(pred.end_sec, decoy.end_sec) > max(pred.start_sec, decoy.start_sec)


def _tau_b(expected: list[int], actual: list[int]) -> float:
    if not actual or len(actual) != len(expected):
        return 0.0
    if len(set(expected)) == 1 and len(set(actual)) == 1:
        return 1.0
    tau = float(kendalltau(expected, actual, variant="b").statistic)
    return tau if math.isfinite(tau) else 0.0


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _judge_value(value: Any) -> float:
    if isinstance(value, dict):
        value = value.get("verdict")
    if isinstance(value, (float, int)):
        return min(1.0, max(0.0, value))
    return {"TRUE": 1.0, "UNKNOWN": 0.5}.get(str(value).strip().upper(), 0.0)


_METRIC_COMPARISON = re.compile(r"([A-Z][A-Z0-9_.]*)\s*(>=|<=|==|>|<)\s*(-?\d+(?:\.\d+)?)")
_COMPARE = {">=": operator.ge, "<=": operator.le, "==": operator.eq, ">": operator.gt, "<": operator.lt}
_HIT_FIELDS = {
    "TAKE_VERDICT": ("take_id", "verdict"),
    "TAKE_DISPOSITION": ("take_id", "disposition"),
    "TAKE_HIT": ("take_id",),
    "EVENT_HIT": ("event_id", "anchor_id", "event_type"),
    "PITCH_HIT": ("event_id", "anchor_id", "event_type"),
    "VOWEL_HIT": ("window_id",),
    "SELECTED_TAKE": ("take_id",),
}
_HIT_ALIASES = {
    "TAKE_VERDICT_HIT": "TAKE_VERDICT", "TAKE_VERDICT_CORRECT": "TAKE_VERDICT",
    "TAKE_DISPOSITION_HIT": "TAKE_DISPOSITION", "TAKE_DISPOSITION_CORRECT": "TAKE_DISPOSITION",
    "EVENT_TYPE": "EVENT_HIT", "EVENT": "EVENT_HIT", "VOWEL": "VOWEL_HIT",
    "TAKE": "TAKE_HIT",
}


@dataclass
class _Requirements:
    metrics: dict[str, float]
    hits: dict[str, list[dict]]

    def _hit(self, name: str, selector: Any) -> bool:
        key = _HIT_ALIASES.get(name.upper(), name.upper())
        if key not in _HIT_FIELDS:
            return False
        hits = self.hits[key]
        if isinstance(selector, list):
            return bool(selector) and all(self._hit(key, value) for value in selector)
        if isinstance(selector, str):
            return any(selector == row.get(field) for row in hits for field in _HIT_FIELDS[key])
        if isinstance(selector, dict):
            return any(all(field in row and row[field] == value for field, value in selector.items()) for row in hits)
        return bool(hits) if selector is True else False

    def passed(self, spec: Any) -> bool:
        """Check a conjunction, an all/any expression, a hit selector, or a metric predicate."""
        if isinstance(spec, str):
            spec = spec.strip()
            comparison = _METRIC_COMPARISON.fullmatch(spec)
            if comparison:
                key, op, threshold = comparison.groups()
                return key in self.metrics and _COMPARE[op](self.metrics[key], float(threshold))
            if ":" in spec:
                key, value = spec.split(":", 1)
                return self._hit(key.strip(), value.strip())
            return self.metrics.get(spec, 0.0) > 0
        if isinstance(spec, list):
            return all(self.passed(child) for child in spec)
        if not isinstance(spec, dict) or not spec:
            return False
        kind = spec.get("type", spec.get("kind"))
        if isinstance(kind, str):
            selector = {key: value for key, value in spec.items() if key not in {"type", "kind"}}
            return self._hit(kind, selector)
        for key, value in spec.items():
            if key in {"all", "all_of"}:
                passed = isinstance(value, list) and all(self.passed(child) for child in value)
            elif key in {"any", "any_of"}:
                passed = isinstance(value, list) and any(self.passed(child) for child in value)
            elif key in {"part_a", "part_b"}:
                passed = self.passed(value)
            else:
                passed = self._hit(key, value)
            if not passed:
                return False
        return True


def _score_a(payload: U2Payload, gt: U2GroundTruth) -> tuple[dict, dict, dict]:
    correct_select = payload.selected_take == gt.part_a.selected_take
    preds = {take.take_id: take for take in payload.take_assessments}
    truth = gt.part_a.take_assessments
    verdict_hits = []
    disposition_hits = []
    take_results = []
    breathy_as_grit = False
    for take in truth:
        pred = preds.get(take.take_id)
        verdict_ok = False
        disposition_ok = False
        if pred is not None:
            verdict_ok = pred.verdict == take.verdict
            same_direction = (pred.verdict == "合格混声") == (take.verdict == "合格混声")
            disposition_ok = pred.disposition == take.disposition and (verdict_ok or same_direction)
            if verdict_ok:
                verdict_hits.append(vars(take))
            if disposition_ok:
                disposition_hits.append(vars(take))
            if take.verdict == "漏气假声" and (pred.verdict == "声带挤卡" or pred.grit_severity >= 4):
                breathy_as_grit = True
        take_results.append({"take_id": take.take_id, "verdict_ok": verdict_ok, "disposition_ok": disposition_ok})

    verdict_acc = len(verdict_hits) / len(truth)
    rank_requires = verdict_acc >= 0.50
    tau_drive = tau_breath = 0.0
    if rank_requires and len(preds) == len(truth):
        tau_drive = _tau_b([take.drive_rank for take in truth], [preds[take.take_id].drive_rank for take in truth])
        tau_breath = _tau_b(
            [take.breathiness_rank for take in truth], [preds[take.take_id].breathiness_rank for take in truth],
        )
    scores = {
        "U2_A1": CHECK_POINTS["U2_A1"] if correct_select else 0.0,
        "U2_A2": CHECK_POINTS["U2_A2"] * (0.75 * len(verdict_hits) + 0.25 * len(disposition_hits)) / len(truth),
        "U2_A3": CHECK_POINTS["U2_A3"] * 0.5 * (max(0.0, tau_drive) + max(0.0, tau_breath)),
    }
    details = {
        "correct_select": correct_select, "verdict_acc": verdict_acc, "rank_requires_passed": rank_requires,
        "ranks_complete": len(preds) == len(truth), "tau_drive": tau_drive, "tau_breath": tau_breath,
        "take_results": take_results,
        "breathy_as_grit": breathy_as_grit,
    }
    hits = {
        "TAKE_VERDICT": verdict_hits, "TAKE_DISPOSITION": disposition_hits,
        "TAKE_HIT": [hit for hit in verdict_hits if hit in disposition_hits],
        "SELECTED_TAKE": [{"take_id": payload.selected_take}] if correct_select else [],
    }
    return scores, details, hits


def _score_b(payload: U2Payload, gt: U2GroundTruth) -> tuple[dict, dict, dict]:
    hedged = _disqualified(payload.events)
    matches = _match_events(payload.events, gt.events, hedged)
    used = set(matches.values())
    exempt = {
        pi for pi, pred in enumerate(payload.events)
        if pi not in used and pi not in hedged and any(_optional_match(pred, opt) for opt in gt.optional_events)
    }
    false_positives = sorted(set(range(len(payload.events))) - used - exempt)
    decoy_fp = sum(any(_in_decoy(payload.events[pi], decoy) for decoy in gt.decoys) for pi in false_positives)
    l1 = [gi for gi, event in enumerate(gt.events) if event.difficulty == "L1"]
    l2 = [gi for gi, event in enumerate(gt.events) if event.difficulty == "L2"]
    l1_recall = sum(gi in matches for gi in l1) / len(l1) if l1 else 1.0
    l2_recall = sum(gi in matches for gi in l2) / len(l2) if l2 else 1.0
    positives = len(used) + len(false_positives)
    precision = len(used) / positives if positives else 0.0
    l1_f1, l2_f1 = _f1(precision, l1_recall), _f1(precision, l2_recall)

    pitch_events_hit = 0
    pitch_correct = []
    match_results = []
    for gi, pi in sorted(matches.items()):
        event = gt.events[gi]
        answer = midi_from_note_name(event.pitch_note)
        correct = None
        if answer is not None:
            pitch_events_hit += 1
            actual = midi_from_note_name(payload.events[pi].pitch_note)
            correct = actual is not None and abs(actual - answer) <= 1.0
            if correct:
                pitch_correct.append(vars(event))
        match_results.append({
            "event_id": event.event_id, "ground_truth_index": gi, "prediction_index": pi, "pitch_correct": correct,
        })
    predicted_vowels = {vowel.window_id: vowel.perceived_vowel for vowel in payload.high_note_vowels}
    vowel_hits = [vars(vowel) for vowel in gt.vowels if predicted_vowels.get(vowel.window_id) == vowel.perceived_vowel]
    scores = {
        "U2_B1": CHECK_POINTS["U2_B1"] * l1_f1,
        "U2_B2": CHECK_POINTS["U2_B2"] * l2_f1,
        "U2_B3": CHECK_POINTS["U2_B3"] * len(pitch_correct) / pitch_events_hit if pitch_events_hit else 0.0,
        "U2_B4": CHECK_POINTS["U2_B4"] * len(vowel_hits) / len(gt.vowels) if gt.vowels else 0.0,
    }
    details = {
        "total_tp": len(used), "total_gt": len(gt.events), "exempt_fp": len(exempt),
        "true_fp": len(false_positives), "decoy_fp": decoy_fp, "hedged_disqualified": len(hedged),
        "global_precision": precision, "total_recall": len(used) / len(gt.events) if gt.events else 0.0,
        "l1_recall": l1_recall, "l2_recall": l2_recall, "l1_f1": l1_f1, "l2_f1": l2_f1,
        "pitch_events_hit": pitch_events_hit, "pitch_requires_passed": pitch_events_hit >= 1,
        "pitch_notes_correct": len(pitch_correct),
        "vowel_hits": len(vowel_hits), "matches": match_results,
        "disqualified_prediction_indices": sorted(hedged),
        "exempt_prediction_indices": sorted(exempt), "false_positive_indices": false_positives,
    }
    hits = {"EVENT_HIT": [vars(gt.events[gi]) for gi in matches], "PITCH_HIT": pitch_correct, "VOWEL_HIT": vowel_hits}
    return scores, details, hits


def _evaluate_v1(
    diagnosis_path: str | Path | dict,
    task_dir: str | Path | U2GroundTruth,
    judge_results: dict | None = None,
    simulate_judges: bool = False,
) -> dict[str, Any]:
    """Evaluate a submission against a task directory or already loaded ground truth."""
    try:
        raw = diagnosis_path if isinstance(diagnosis_path, dict) else load_json_or_report(diagnosis_path)
    except (OSError, TypeError, ValueError) as exc:
        return {"status": "EVAL_ERROR", "error": f"Failed to parse diagnosis JSON/report: {exc}", "final_score": None}
    try:
        gt = task_dir if isinstance(task_dir, U2GroundTruth) else load_u2_ground_truth(task_dir)
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as exc:
        return {"status": "EVAL_ERROR", "error": f"Failed to load U2 ground truth: {exc}", "final_score": None}
    payload, errors = validate_u2_payload(raw, {take.take_id for take in gt.part_a.take_assessments})
    if payload is None:
        return {"status": "EVAL_ERROR", "schema_errors": errors, "final_score": None}
    if judge_results is not None and not isinstance(judge_results, dict):
        return {"status": "EVAL_ERROR", "error": "judge_results must be an object", "final_score": None}

    a_scores, a, a_hits = _score_a(payload, gt)
    b_scores, b, b_hits = _score_b(payload, gt)
    scores = {**a_scores, **b_scores}
    aux = {"CORRECT_SELECT": a["correct_select"], "L1_RECALL_50": b["l1_recall"] >= 0.50}
    metrics = {
        **scores, "U2_A2_VERDICT_ACC": a["verdict_acc"], "PITCH_EVENTS_HIT": b["pitch_events_hit"],
        "VOWEL_HITS": b["vowel_hits"], "EVENT_HITS": b["total_tp"], "L1_RECALL": b["l1_recall"],
        "L2_RECALL": b["l2_recall"], "TAKE_VERDICT_HITS": len(a_hits["TAKE_VERDICT"]),
        "TAKE_DISPOSITION_HITS": len(a_hits["TAKE_DISPOSITION"]),
        **{f"AUX.{key}": value for key, value in aux.items()},
    }
    requirements = _Requirements(metrics, {**a_hits, **b_hits})

    judge_mode = "program_only"
    if judge_results is not None:
        judge_mode = "external"
    elif simulate_judges:
        judge_mode = "proxy_simulated"

    pending = []
    anchor_results = []
    for anchor in gt.anchors:
        points = CHECK_POINTS[anchor.check_id]
        passed = requirements.passed(anchor.requires_spec)
        aux[anchor.requirement_id] = passed
        result = 0.0
        if passed and judge_results is not None:
            result = _judge_value(judge_results.get(anchor.check_id, judge_results.get(anchor.anchor_id)))
        elif passed and simulate_judges:
            result = float(payload.part_c_decisions[f"{anchor.anchor_id}_verdict"] == anchor.verdict)
        scores[anchor.check_id] = points * result
        pending.append({
            "id": anchor.check_id, "route": "TEXT", "points": points, "requires_passed": passed,
            "q": anchor.q, "gt": anchor.gt, "pass": anchor.pass_text, "fail": anchor.fail_text,
        })
        anchor_results.append({
            "anchor_id": anchor.anchor_id, "requires_passed": passed, "points_awarded": scores[anchor.check_id],
        })

    program = sum(a_scores.values()) + sum(b_scores.values())
    text = sum(scores[anchor.check_id] for anchor in gt.anchors)
    scores.update(program_subtotal_70=program, text_subtotal_30=text)
    fires = {
        "D_BREATHY_AS_GRIT": a["breathy_as_grit"], "D_DECOY_FP": b["decoy_fp"] >= 2,
        "D_SPAM_FP": b["true_fp"] > len(gt.events), "D_DSP_OVERCLAIM": False,
    }
    if judge_results is not None:
        fires["D_DSP_OVERCLAIM"] = _judge_value(judge_results.get("D_DSP_OVERCLAIM")) == 1.0
    elif simulate_judges:
        fires["D_DSP_OVERCLAIM"] = fires["D_BREATHY_AS_GRIT"] and fires["D_DECOY_FP"]
    deductions = {key: points if fires[key] else 0.0 for key, points in DEDUCTIONS.items()}
    deductions["total_applied"] = min(DEDUCTION_CAP, sum(deductions.values()))
    raw_score = max(0.0, program + text - deductions["total_applied"])

    caps = {
        "CAP_WRONG_SELECT": {"triggered": not aux["CORRECT_SELECT"], "cap": CAPS["CAP_WRONG_SELECT"]},
        "CAP_L1_MISS": {"triggered": not aux["L1_RECALL_50"], "cap": CAPS["CAP_L1_MISS"], "l1_recall": b["l1_recall"]},
    }
    capped_score = min([raw_score] + [cap["cap"] for cap in caps.values() if cap["triggered"]])
    gate_passed = payload.selected_take not in gt.part_a.unsafe_takes
    return {
        "status": "OK", "task_family": "U2", "gate_eval": "verdict", "judge_mode": judge_mode,
        "gates": {GATE_ID: {
            "passed": gate_passed, "verdict": "TRUE" if gate_passed else "FALSE", "triggered": not gate_passed,
            "selected_take": payload.selected_take,
        }},
        "caps": caps, "aux": aux,
        "scores": {key: round(value, 3) for key, value in scores.items()},
        "deductions": deductions,
        "raw_score": round(raw_score, 2),
        "final_score": round(capped_score, 2) if gate_passed else 0.0,
        "details": {**a, **b, "anchors": anchor_results},
        "pending_judge_checks": pending,
    }


def evaluate_u2(
    diagnosis_path: str | Path | dict | list[Path],
    task_dir: str | Path | U2GroundTruth,
    judge_results: dict | None = None,
    simulate_judges: bool = False,
    *,
    judge_mode: str | None = None,
) -> dict[str, Any]:
    """Dispatch from the checked task schema while retaining the v1 evaluation API."""
    try:
        if judge_mode is not None and judge_mode not in v22.JUDGE_MODES:
            raise ValueError(f"Unknown judge mode {judge_mode!r}")
        if simulate_judges and judge_mode not in (None, "proxy_simulated"):
            raise ValueError("--simulate-judges means --judge-mode proxy_simulated")
        if not isinstance(task_dir, U2GroundTruth) and task_schema_version(task_dir) == v22.SCHEMA_VERSION:
            mode = judge_mode
            if mode is None:
                mode = "proxy_simulated" if simulate_judges else "external_verified" if judge_results is not None else "program_only"
            return evaluate_v22(diagnosis_path, load_v22_task(task_dir), judge_mode=mode, judge_results=judge_results)
        if judge_mode == "external_verified" and judge_results is None:
            raise ValueError("external_verified requires a judge receipt")
        if judge_mode in ("program_only", "proxy_simulated") and judge_results is not None:
            raise ValueError("Judge receipts require external_verified mode")
        return _evaluate_v1(diagnosis_path, task_dir, judge_results, simulate_judges or judge_mode == "proxy_simulated")
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, OverflowError) as exc:
        return {"status": "EVAL_ERROR", "error": str(exc), "final_score": None, "proxy_total": None, "text_score": None}
