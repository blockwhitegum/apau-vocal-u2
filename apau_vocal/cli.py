"""Command-line entry points for U2 curation, evaluation and baseline checks."""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from fnmatch import fnmatchcase
from pathlib import Path

from . import v22_spec as v22
from .audio_ops import check_task_audio
from .baselines import run_all_baselines
from .build_u2_task import DEFAULT_TASK_DIR, DEFAULT_VOCALSET_DIR, build_u2_task
from .eval_u2 import evaluate_u2
from .fetch_vocalset import ARCHIVES, RangeZipReader, profile_candidates
from .schemas import LEGACY_SCHEMA_VERSION, build_u2_rubric_skeleton, load_json_or_report, load_part_c_anchors, load_u2_rubric


def _emit(data, out: Path | None = None) -> None:
    if out is None:
        print(json.dumps(data, indent=2, allow_nan=False))
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _eval(args: argparse.Namespace) -> int:
    try:
        judge = load_json_or_report(args.judge_results) if args.judge_results else None
    except (OSError, ValueError) as exc:
        result = {"status": "EVAL_ERROR", "error": f"Failed to load judge_results: {exc}", "final_score": None}
    else:
        submission = args.diagnosis[0] if len(args.diagnosis) == 1 else args.diagnosis
        result = evaluate_u2(submission, args.task_dir, judge_results=judge,
                             simulate_judges=args.simulate_judges, judge_mode=args.judge_mode)
    _emit(result, args.out)
    return 0 if result["status"] == "OK" else 2


def _baselines(args: argparse.Namespace) -> int:
    report = run_all_baselines(args.task_dir, args.work_dir, args.report_md, seeds=args.seeds, judge_mode=args.judge_mode)
    scores = {name: {"score": item["score"], "passed": item["passed"]} for name, item in report["baselines"].items()}
    if report.get("schema_version") == v22.SCHEMA_VERSION:
        _emit({"status": report["status"], "judge_mode": report["judge_mode"], "seeds": report["seeds"],
               "baselines": scores, "seed_maxima": {key: item["max"] for key, item in report["stress"].items()},
               "failed_checks": report["failed_checks"]})
        return int(args.enforce_thresholds and not report["passed"])
    _emit(scores)
    return int(not report["passed"])


def _rubric(args: argparse.Namespace) -> int:
    if args.task_dir is not None:
        rubric = load_u2_rubric(args.task_dir, args.task_id)
    else:
        rubric = build_u2_rubric_skeleton(args.task_id, load_part_c_anchors(args.anchors) if args.anchors else None)
    _emit(rubric, args.out)
    return 0


def _audio(args: argparse.Namespace) -> int:
    if not (args.directory or args.task_dir):
        raise ValueError("Provide a task directory or --task-dir")
    result = check_task_audio(args.task_dir or args.directory)
    _emit(result, args.out)
    return 0 if result["ok"] else 1


def _build_task(args: argparse.Namespace) -> int:
    _emit(build_u2_task(args.task_dir, vocalset_dir=args.vocalset_dir,
                        schema_version=args.schema_version, form_seed=args.form_seed))
    return 0


def _fetch(args: argparse.Namespace) -> int:
    if not args.list and (args.out_dir is None or not (args.member or args.pattern)):
        raise ValueError("Extraction requires --out-dir and at least one --member or --pattern")
    reader = RangeZipReader(ARCHIVES[args.archive], timeout=args.timeout)
    names = reader.names()
    missing = set(args.member).difference(names)
    if missing:
        raise ValueError(f"ZIP members not found: {', '.join(sorted(missing))}")
    selected = [
        name for name in names
        if (not args.member and not args.pattern) or name in args.member
        or any(fnmatchcase(name, pattern) for pattern in args.pattern)
    ]
    if not args.list and not selected:
        raise ValueError("No ZIP members matched the selection")
    _emit(selected if args.list else [str(reader.extract(name, args.out_dir)) for name in selected])
    return 0


def _profile(args: argparse.Namespace) -> int:
    rows = profile_candidates(args.wav_dir, args.out_csv, body_gender=args.body_gender)
    _emit({"files_profiled": len(rows), "csv": str(args.out_csv), "json": str(args.out_csv.with_suffix(".json"))})
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m apau_vocal", description="APAU U2 vocal diagnosis and evaluation")
    commands = parser.add_subparsers(dest="command", required=True)

    evaluate = commands.add_parser("eval-u2", help="score a U2 diagnosis")
    evaluate.add_argument("--task-dir", type=Path, required=True)
    evaluate.add_argument("--diagnosis", "--submission", type=Path, action="append", required=True,
                          help="JSON or Markdown submission (repeat to provide both)")
    evaluate.add_argument("--judge-results", type=Path)
    evaluate.add_argument("--judge-mode", choices=v22.JUDGE_MODES)
    evaluate.add_argument("--simulate-judges", action="store_true", help="use proxy_simulated judging")
    evaluate.add_argument("--out", type=Path)
    evaluate.set_defaults(run=_eval)

    baselines = commands.add_parser("run-baselines", help="replay the task's baseline suite")
    baselines.add_argument("--task-dir", type=Path, required=True)
    baselines.add_argument("--work-dir", type=Path, required=True)
    baselines.add_argument("--report-md", type=Path, required=True)
    baselines.add_argument("--judge-mode", choices=v22.JUDGE_MODES, default="proxy_simulated")
    baselines.add_argument("--seeds", type=int, default=100, help="v2.2 relabeling seeds per family")
    baselines.add_argument("--enforce-thresholds", action="store_true", help="exit 1 if a v2.2 redline fails")
    baselines.set_defaults(run=_baselines)

    export = commands.add_parser("export-rubric", help="export the MU v2.6 Stage 0 rubric")
    export.add_argument("--task-type", choices=["U2"], default="U2")
    export.add_argument("--task-id", required=True)
    anchor_source = export.add_mutually_exclusive_group()
    anchor_source.add_argument("--anchors", type=Path)
    anchor_source.add_argument("--task-dir", type=Path)
    export.add_argument("--out", type=Path)
    export.set_defaults(run=_rubric)

    audio = commands.add_parser("check-audio", help="check the task WAVs and total duration")
    audio.add_argument("directory", type=Path, nargs="?")
    audio.add_argument("--task-dir", type=Path)
    audio.add_argument("--out", type=Path)
    audio.set_defaults(run=_audio)

    build = commands.add_parser("build-u2-task", help="assemble the real-audio U2 task from local VocalSet WAVs")
    build.add_argument("--vocalset-dir", "--source-dir", type=Path, default=DEFAULT_VOCALSET_DIR,
                       help="local VocalSet FULL directory")
    build.add_argument("--task-dir", "--out-dir", type=Path, default=DEFAULT_TASK_DIR)
    build.add_argument("--schema-version", choices=(LEGACY_SCHEMA_VERSION, v22.SCHEMA_VERSION), default=v22.SCHEMA_VERSION)
    build.add_argument("--form-seed", type=int, default=v22.DEFAULT_FORM_SEED)
    build.set_defaults(run=_build_task)

    fetch = commands.add_parser("fetch-vocalset", help="list or selectively extract WAVs from a remote VocalSet ZIP")
    fetch.add_argument("--archive", choices=ARCHIVES, default="vocalset11")
    fetch.add_argument("--list", action="store_true")
    fetch.add_argument("--member", action="append", default=[], help="exact ZIP member name, repeatable")
    fetch.add_argument("--pattern", action="append", default=[], help="ZIP member name glob, repeatable")
    fetch.add_argument("--out-dir", type=Path)
    fetch.add_argument("--timeout", type=float, default=30.0)
    fetch.set_defaults(run=_fetch)

    profile = commands.add_parser("profile-candidates", help="measure candidate WAVs for curation")
    profile.add_argument("--wav-dir", type=Path, required=True)
    profile.add_argument("--out-csv", type=Path, required=True)
    profile.add_argument("--body-gender", choices=["male", "female"], default="male")
    profile.set_defaults(run=_profile)

    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (OSError, KeyError, RuntimeError, ValueError, zlib.error) as exc:
        print(f"{args.command}: {exc}", file=sys.stderr)
        return 2
