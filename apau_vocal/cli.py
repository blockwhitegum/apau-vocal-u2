"""Command-line entry points for U2-Vocal."""

from __future__ import annotations

import argparse
from fnmatch import fnmatchcase
import json
from pathlib import Path
import sys
import zlib

from .audio_ops import check_task_audio
from .build_u2_task import DEFAULT_STAGING_DIR, DEFAULT_TASK_DIR, build_u2_task
from .eval_u2 import evaluate_submission_file
from .fetch_vocalset import ARCHIVES, RangeZipReader


def _emit(result) -> None:
    print(json.dumps(result, indent=2, allow_nan=False))


def _build(args: argparse.Namespace) -> int:
    _emit(build_u2_task(args.staging_dir, args.out_dir))
    return 0


def _check_audio(args: argparse.Namespace) -> int:
    result = check_task_audio(args.task_dir)
    _emit(result)
    return 0 if result["ok"] else 1


def _evaluate(args: argparse.Namespace) -> int:
    result = evaluate_submission_file(
        args.task_dir, args.submission, judge_results_path=args.judge_results, simulate_judges=args.simulate_judges,
    )
    _emit(result)
    return 0 if result["status"] == "OK" else 2


def _baselines(args: argparse.Namespace) -> int:
    from .baselines import run_baselines

    report = run_baselines(args.task_dir)
    _emit(report)
    return int(args.enforce_thresholds and not report["passed"])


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
    if not args.list:
        for name in selected:
            reader.extract(name, args.out_dir)
    _emit(selected)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m apau_vocal", description="U2-Vocal v3.0")
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build-u2", help="rebuild the task from staged VocalSet recordings")
    build.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING_DIR)
    build.add_argument("--out-dir", type=Path, default=DEFAULT_TASK_DIR)
    build.set_defaults(run=_build)

    audio = commands.add_parser("check-audio", help="verify the delivered WAVs and masking sweep")
    audio.add_argument("--task-dir", type=Path, default=DEFAULT_TASK_DIR)
    audio.set_defaults(run=_check_audio)

    evaluate = commands.add_parser("eval-u2", help="score a JSON or Markdown submission")
    evaluate.add_argument("--task-dir", type=Path, default=DEFAULT_TASK_DIR)
    evaluate.add_argument("--submission", type=Path, required=True)
    judges = evaluate.add_mutually_exclusive_group()
    judges.add_argument("--judge-results", type=Path, help="formal judge results JSON")
    judges.add_argument("--simulate-judges", action="store_true", help="debug scoring using closed decisions as a proxy")
    evaluate.set_defaults(run=_evaluate)

    baselines = commands.add_parser("run-baselines", help="score the built-in controls and blind DSP attacks")
    baselines.add_argument("--task-dir", type=Path, default=DEFAULT_TASK_DIR)
    baselines.add_argument("--enforce-thresholds", action="store_true", help="exit 1 if any score threshold fails")
    baselines.set_defaults(run=_baselines)

    fetch = commands.add_parser("fetch-vocalset", help="list or selectively extract WAVs from a remote VocalSet ZIP")
    fetch.add_argument("--archive", choices=ARCHIVES, default="vocalset11")
    fetch.add_argument("--list", action="store_true")
    fetch.add_argument("--member", action="append", default=[], help="exact ZIP member name, repeatable")
    fetch.add_argument("--pattern", action="append", default=[], help="ZIP member name glob, repeatable")
    fetch.add_argument("--out-dir", type=Path)
    fetch.add_argument("--timeout", type=float, default=30.0)
    fetch.set_defaults(run=_fetch)

    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (OSError, KeyError, RuntimeError, ValueError, zlib.error) as exc:
        print(f"{args.command}: {exc}", file=sys.stderr)
        return 2
