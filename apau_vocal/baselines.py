"""Replay the scored reference, blind DSP attacks, and guessing controls."""

from copy import deepcopy
from pathlib import Path

from .eval_u2 import evaluate_answer, load_submission, load_task_truth
from .schemas import BENCHMARK_VERSION, EVENT_TRACK, EVENT_TRACK_SECONDS, EVENT_TYPES, MIX_IDS, WINDOW_TRACK, write_json
from .vocal_dsp import (
    read_technique_windows, run_chimera_dsp_attack, run_vocal_carrier_attack, run_vocal_dsp_attack,
    run_vocal_dsp_sliding_attack,
)

BASELINE_THRESHOLDS = {
    "gt": ("==", 100.0),
    "chimera_dsp": ("<=", 30.0),
    "vocal_dsp": ("<=", 30.0),
    "vocal_dsp_sliding": ("<=", 30.0),
    "vocal_carrier_attack": ("<=", 30.0),
    "blind": ("<=", 15.0),
    "spam_fp": ("<=", 10.0),
    "hedge": ("<=", 10.0),
}


def _one_slip(answer, truth):
    answer = deepcopy(answer)
    events = answer["part_b"]["events"]
    missed = next(event for event in reversed(truth["part_b"]["events"]) if event["difficulty"] == "L2")
    answer["part_b"]["events"] = [
        event for event in events
        if (event["start_sec"], event["end_sec"], event["event_type"])
        != (missed["start_sec"], missed["end_sec"], missed["event_type"])
    ]
    return answer


def _blind(windows):
    selected = MIX_IDS[(len(MIX_IDS) - 1) // 2]
    return {
        "part_a": {
            "selected_mix": selected,
            "mix_assessments": [
                {"mix_id": mix_id, "verdict": "合格颤音主唱混音" if mix_id == selected else "主唱平直无颤音",
                 "disposition": "核验放行" if mix_id == selected else "退回重选主唱轨",
                 "lead_prominence": "主唱清晰", "backing_confounder": False, "evidence": "固定模板猜测。"}
                for mix_id in MIX_IDS
            ],
        },
        "part_b": {
            "events": [],
            "technique_windows": [
                {"track_id": WINDOW_TRACK, "window_id": window["window_id"], "technique": "双声部均平稳",
                 "dsp_trap_note": "固定模板猜测。"}
                for window in windows
            ],
        },
        "part_c_decisions": {
            "q1_verdict": "核验放行", "q2_verdict": "标为主唱技法", "q3_verdict": "核验放行",
            "q4_verdict": "以单音DSP为准", "q5_verdict": "统一降低伴奏重混",
        },
    }


def _event(start, end, label, evidence):
    return {"track_id": EVENT_TRACK, "start_sec": start, "end_sec": end,
            "event_type": label, "evidence": evidence}


def _spam(windows):
    answer = _blind(windows)
    labels = sorted(EVENT_TYPES)
    answer["part_b"]["events"] = [
        _event(index * 0.5, (index + 1) * 0.5, labels[index % len(labels)], "密集时间网格。")
        for index in range(round(EVENT_TRACK_SECONDS / 0.5))
    ]
    return answer


def _hedge(windows):
    answer = _blind(windows)
    labels = sorted(EVENT_TYPES)
    answer["part_b"]["events"] = [
        _event(start, start + 0.5, label, "同窗堆叠标签。")
        for start in range(round(EVENT_TRACK_SECONDS)) for label in labels
    ] + [_event(0.0, EVENT_TRACK_SECONDS, label, "全轨跨度。") for label in labels]
    return answer


def _render_report(report):
    lines = [
        "# U2-Vocal v3.0 baseline verification", "",
        "Scores use simulated text judges. The one-slip reference omits one L2 event.",
        "", "| Baseline | Score | Required | Result |", "| --- | ---: | ---: | --- |",
    ]
    for name, row in report["baselines"].items():
        score = f"{row['score']:.2f}" if row["score"] is not None else "Error"
        if row["operator"] is None:
            required, status = "—", "Reference"
        else:
            required = f"{'=' if row['operator'] == '==' else '≤'} {row['threshold']:.2f}"
            status = "PASS" if row["passed"] else "FAIL"
        lines.append(f"| `{name}` | {score} | {required} | {status} |")
    return "\n".join(lines) + "\n"


def run_baselines(task_dir: Path, *, write_reports: bool = True) -> dict:
    """Generate attacks from public input and score them against the private key."""
    task_dir = Path(task_dir)
    public, private = task_dir / "input", task_dir / "private"
    windows = read_technique_windows(public)
    truth, decoys = load_task_truth(task_dir)
    reference = load_submission(private / "gt_submission.json")
    answers = {
        "gt": reference,
        "human_1slip": _one_slip(reference, truth),
        "chimera_dsp": run_chimera_dsp_attack(public),
        "vocal_dsp": run_vocal_dsp_attack(public),
        "vocal_dsp_sliding": run_vocal_dsp_sliding_attack(public),
        "vocal_carrier_attack": run_vocal_carrier_attack(public),
        "blind": _blind(windows),
        "spam_fp": _spam(windows),
        "hedge": _hedge(windows),
    }
    rows = {}
    for name, answer in answers.items():
        result = evaluate_answer(answer, truth, decoys, simulate_judges=True)
        score = result["final_score"]
        operator, limit = BASELINE_THRESHOLDS.get(name, (None, None))
        passed = None
        if operator is not None:
            passed = score is not None and (score == limit if operator == "==" else score <= limit)
        rows[name] = {"score": score, "operator": operator, "threshold": limit, "passed": passed, "result": result}
    failed = [name for name, row in rows.items() if row["passed"] is False]
    report = {
        "benchmark_version": BENCHMARK_VERSION, "judge_mode": "simulated", "passed": not failed,
        "failed_checks": failed, "baselines": rows,
    }
    if write_reports:
        write_json(private / "baseline_report.json", report)
        (private / "baseline_report.md").write_text(_render_report(report), encoding="utf-8", newline="\n")
    return report
