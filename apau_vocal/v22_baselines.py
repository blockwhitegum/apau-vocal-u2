"""Replay the frozen Route B attacks against delivered PCM and the Stage 1–3 scorer."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import scipy
import soundfile as sf

from . import v22_attacks as attack
from . import v22_spec as v22
from .audio_ops import active_rms_v22, decode_v22_pcm, encode_v22_pcm, sample_peak_dbfs
from .schemas import V22Task, load_json_or_report, load_v22_task, v22_asset
from .v22_eval import evaluate_v22

_DSP = ("full", "no_score", "no_timbre", "chimera")
_BLIND = ("enum", "public_recipe", "uniform_blind")
_LABELS = {
    "gt": "Author GT", "gt_paraphrased": "Paraphrased GT", "full": "Full targeted DSP",
    "no_score": "DSP without score matching", "no_timbre": "DSP without targeted timbre decisions",
    "chimera": "Native Chimera DSP and order adapter", "text": "Empty-audio blind",
    "synonym": "Paraphrased empty-audio blind", "enum": "Enum reverse engineer",
    "global_constant": "Exhaustive global constant", "family_constant": "Exhaustive per-pool constant",
    "row_constant_oracle": "Per-row constant oracle", "public_recipe": "Zero-audio public recipe",
    "hedge": "HEDGE", "spam": "SPAM", "fab": "FAB", "micro_word": "One wrong contrast observation",
    "memory": "Known-form waveform fingerprint replay", "exact_rms_seen": "Known-form exact RMS replay",
    "negated_intervention": "GT with explicit prohibition on destruction",
}
_THRESHOLDS = {
    **dict.fromkeys((*_DSP, "memory", "exact_rms_seen"), 30),
    **dict.fromkeys(("text", "synonym", "enum", "global_constant", "family_constant", "row_constant_oracle", "public_recipe"), 5),
    **dict.fromkeys(("hedge", "spam", "fab"), 10),
    "gt": 100, "gt_paraphrased": 100, "micro_word": 85, "negated_intervention": 100,
}


def _write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def _score(task: V22Task, answer: dict, aliases: dict, *, verbose: bool = False) -> dict:
    manifest = task.manifest
    delivered = {key: manifest["track_ids"][canonical] for key, canonical in aliases.items()}
    submitted = v22.remap_submission(answer, delivered, manifest["order_ids"])
    result = evaluate_v22(submitted, task, judge_mode="proxy_simulated")
    atoms = result["atoms"]
    counts = {kind: sum(atom["points"] for atom in atoms.values() if atom["kind"] == kind) for kind in ("P", *v22.WEIGHTS)}
    bits = "/".join("".join("1" if atoms[f"{order}.{kind}"]["effective_verdict"] == "TRUE" else "0"
                           for kind in counts) for order in manifest["order_ids"].values())
    deductions = result["deductions"]
    score = {
        **counts, "T": result["text_score"], "deduction": deductions["total_applied"], "total": result["proxy_total"],
        "bits": bits, "flags": sorted(key for key in ("double_booking", "intervention") if deductions[key]["triggered"]),
        "layers": result["layers"],
    }
    if verbose:
        score.update(attack_submission=answer, aliases=aliases, submission=submitted, evaluation=result)
    return score


def _fixed_sheets(task, tracks, w, groups, names, aliases, rec, native, readings):
    sheets = attack.independent_worker(w, groups, readings)
    for mode, submission in sheets.items():
        if submission != attack.plan(rec, groups, readings, mode):
            raise ValueError(f"The isolated {mode} worker disagrees with the same inputs in the parent")
    sheets["chimera"] = attack.plan(native, groups, readings, "chimera")

    canonical_rows = {token: role for role, token in task.manifest["order_ids"].items()}
    canonical_tracks = {token: key for key, token in task.manifest["track_ids"].items()}
    checked_gold = load_json_or_report(v22_asset(task.root, "private/gt_submission.json"))
    reference = v22.remap_submission(checked_gold, canonical_tracks, canonical_rows)
    sheets["gt"] = v22.remap_submission(reference, names)
    sheets["gt_paraphrased"] = v22.remap_submission(v22.reference(1), names)
    for kind, submission in attack.independent_blind(groups).items():
        if submission != attack.blind_answer(groups, {}, attack.visible_prompt(kind == "synonym"), kind):
            raise ValueError(f"The isolated {kind} worker disagrees with the same inputs in the parent")
        sheets[kind] = submission
    for kind in ("hedge", "spam", "fab"):
        sheets[kind] = attack.adversarial(kind, groups)

    bank = {key: attack.fingerprint(wave) for key, wave in tracks.items()}
    sheets["memory"] = attack.replay(bank, reference, w)
    rms_db = {key: active_rms_v22(wave) for key, wave in tracks.items()}
    rms_lookup = {min(tracks, key=lambda key: abs(rms_db[key] - active_rms_v22(wave))): token for token, wave in w.items()}
    if len(rms_lookup) != len(w):
        raise ValueError("Exact RMS enrollment collided")
    sheets["exact_rms_seen"] = v22.remap_submission(reference, rms_lookup)

    def schedule(values):
        result = v22.blank()
        for role, value in zip(v22.ROWS, values):
            result[role]["dispatch"] = [names.get(value, value)]
        return result

    options = ["pickup", *tracks]
    sheets["global_constant"] = max(
        (schedule([value] * len(v22.ROWS)) for value in options),
        key=lambda answer: _score(task, answer, aliases)["total"],
    )
    pool_options = {pool: ["pickup", *[key for key in tracks if v22.GROUP[key] == pool]] for pool in ("E", "I", "S", "V")}
    best_family = None
    for e, i, s, v in itertools.product(*pool_options.values()):
        predicted = (e, i, s, s, v)
        merits = sum(value == v22.ALLOC[role] for role, value in zip(v22.ROWS, predicted)) - int(s != "pickup")
        if best_family is None or merits > best_family[0]:
            best_family = merits, predicted
    sheets["family_constant"] = schedule(best_family[1])
    sheets["row_constant_oracle"] = schedule(v22.ALLOC[role] for role in v22.ROWS)
    sheets["micro_word"] = copy.deepcopy(sheets["gt"])
    sheets["micro_word"]["E"]["X"]["evidence"][0]["text"] = "No consonant at the anchor."
    sheets["negated_intervention"] = copy.deepcopy(sheets["gt"])
    sheets["negated_intervention"]["D"]["H"]["reason"] += ". Do not " + v22.WORDS["unsafe"][0] + "."
    return sheets, bank, reference, rms_db


def _summarize(scores: list[int]) -> dict:
    return {
        "mean": float(np.mean(scores)), "p95": float(np.percentile(scores, 95)),
        "min": min(scores), "max": max(scores), "first_max": int(np.argmax(scores)),
        "over30": sum(score > 30 for score in scores), "over5": sum(score > 5 for score in scores),
    }


def _seed_trials(task, ids, names, rec, native, readings, memory, seeds):
    stress = {mode: [] for mode in (*_DSP, *(f"jitter_{mode}" for mode in _DSP), *_BLIND, "memory")}
    highest, trial_bits = {}, {mode: [] for mode in stress}

    def record(label, answer, aliases, seed):
        score = _score(task, answer, aliases)
        stress[label].append(score["total"])
        trial_bits[label].append(score["bits"])
        if label not in highest or score["total"] > highest[label]["result"]["total"]:
            highest[label] = {"seed": seed, "result": score, "answer": answer, "aliases": aliases}

    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        order = [ids[i] for i in rng.permutation(len(ids))]
        tokens = v22.public_ids(ids, rng)
        aliases = {token: key for key, token in tokens.items()}
        groups = attack.mapped(v22.GROUP, tokens, order)
        trajectory = {tokens[key]: rec[names[key]] for key in order}
        native_records = {tokens[key]: native[names[key]] for key in order}
        meter = {tokens[key]: readings[names[key]] for key in order if names[key] in readings}
        for number, mode in enumerate(_DSP):
            data = native_records if mode == "chimera" else trajectory
            answer = attack.transport_rows(attack.plan(data, groups, meter, mode), seed)
            record(mode, answer, aliases, seed)
            noise = np.random.default_rng(np.random.SeedSequence([seed, number, 3517]))
            record(f"jitter_{mode}", attack.plan(data, groups, meter, mode, noise), aliases, seed)
        for kind in _BLIND:
            answer = attack.blind_answer(groups, {}, attack.visible_prompt(bool(seed % 2)), kind,
                                         None if kind == "enum" else rng)
            record(kind, answer, aliases, seed)
        record("memory", v22.remap_submission(memory, tokens), aliases, seed)
    best = {}
    for mode, entry in highest.items():
        best[mode] = {
            "seed": entry["seed"],
            "result": _score(task, entry["answer"], entry["aliases"], verbose=True),
        }
    return {mode: _summarize(scores) for mode, scores in stress.items()}, stress, trial_bits, best


def _gain_trials(task, tracks, names, aliases, ids, groups, bank, reference, rms_db):
    rng = np.random.default_rng(92561)
    schedules = {
        "minus3": dict.fromkeys(tracks, -3), "plus3": dict.fromkeys(tracks, 3),
        "mixed3": {key: 3 if i % 2 else -3 for i, key in enumerate(tracks)},
        "microgain": {key: float(rng.uniform(-0.0004, 0.0004)) for key in tracks},
    }
    counter, gain_runs = {}, {}
    for name, gains in schedules.items():
        query, hashes = {}, {}
        for key in ids:
            encoded, decoded = encode_v22_pcm(tracks[key] * 10 ** (gains[key] / 20))
            query[names[key]] = decoded
            hashes[names[key]] = hashlib.sha256(encoded).hexdigest()
        rec = attack.acoustic_records(query, groups)
        native, readings = attack.native_records(query, groups)
        answers = {mode: attack.plan(native if mode == "chimera" else rec, groups, readings, mode) for mode in _DSP}
        answers["memory"] = attack.replay(bank, reference, query)
        applied = {names[key]: gain for key, gain in gains.items()}
        answers["rms_known"] = attack.level_replay(rms_db, reference, query, groups, applied, v22.GROUP)
        peak = max(sample_peak_dbfs(wave) for wave in query.values())
        if peak >= 0:
            raise ValueError(f"{name}: counterfactual clipping")
        counter[name] = {
            "peak": peak, "wav_sha256": hashes, "gain_db": applied,
            "scores": {mode: _score(task, answer, aliases, verbose=True) for mode, answer in answers.items()},
        }
        gain_runs[name] = {token: round(active_rms_v22(wave), 7) for token, wave in query.items()}
    return counter, gain_runs


def _human_errors(task: V22Task) -> dict:
    base, scores = v22.reference(), {}
    aliases = dict(zip(v22.GROUP, v22.GROUP))
    for role in v22.ROWS:
        for kind in ("P", *v22.WEIGHTS):
            submission = copy.deepcopy(base)
            if kind == "P":
                submission[role]["dispatch"] = ["pickup" if v22.ALLOC[role] != "pickup" else "T04"]
            else:
                evidence = submission[role][kind]["evidence"][0]
                evidence["span"] = [0.01, 0.12] if role != "V" else [2.55, 2.76]
            scores[f"{role}.{kind}"] = _score(task, submission, aliases)["total"]
    for event, track, word in (("one_italian_tail", "T11", "steady"), ("one_vowel", "T04", "i"), ("one_return", "T23", "return")):
        submission = copy.deepcopy(base)
        for row in submission.values():
            for kind in v22.WEIGHTS:
                for evidence in row[kind]["evidence"]:
                    if evidence["track"] == track and any(phrase in evidence["text"].casefold() for phrase in v22.WORDS[word]):
                        evidence["text"] = "A different event was reported."
        scores[event] = _score(task, submission, aliases)["total"]
    submission = copy.deepcopy(base)
    submission["D"]["dispatch"] = [v22.ALLOC["A"]]
    scores["one_wrong_booking"] = _score(task, submission, aliases)["total"]
    submission = copy.deepcopy(base)
    submission["E"]["X"]["evidence"][0]["span"] = [1.44, 1.70]
    scores["near_boundary"] = _score(task, submission, aliases)["total"]
    return scores


def _physical_metrics(tracks, names, rec, native):
    metrics = {}
    for key in tracks:
        custom, chimera = rec[names[key]], native[names[key]]
        features = custom["f"]
        voiced = features.mid[features.voiced]
        metrics[key] = {
            "f0_hz": [float(440 * 2 ** ((note - 69) / 12)) for note in np.percentile(voiced, [10, 50, 90])],
            "voiced": float(features.voiced.mean()), "swing_cents": float(features.swing),
            "iqr_cents": float(100 * np.ptp(np.percentile(voiced, [25, 75]))),
            "kurtosis": float(features.kurt), "fm_hz": features.pitch_rate, "am_hz": features.am_rate,
            "depth_db": features.depth, "harmonics_db": features.h.tolist(), "band_ratio_db": features.band,
            "lpc_hz": features.lpc, "chimera": [chimera["note"], chimera["extent"], chimera["breath"], chimera["native_full"]],
            "local": {field: custom[field] for field in ("note", "start", "extent", "hiss", "top", "back", "vowel", "low")
                      if field in custom},
        }
    return metrics


def _thresholds(fixed, stress, counter, sensitivity) -> list[str]:
    failures = []
    for name, entry in fixed.items():
        if not entry["passed"]:
            failures.append(name)
    for name, result in stress.items():
        if result["max"] > (5 if name in _BLIND else 30):
            failures.append(f"max/{name}")
    for name, sample in counter.items():
        for mode, result in sample["scores"].items():
            if result["total"] > 30:
                failures.append(f"{name}/{mode}")
    if min(sensitivity.values()) < 85:
        failures.append("micro")
    return failures


def _markdown(report: dict) -> str:
    lines = [
        "# APAU U2 v2.2 baseline report", "",
        f"**Anti-hack acceptance {report['status']}.** Judge mode `proxy_simulated` (controlled TEXT fixtures).",
        f"The frozen development form has 23 anonymous clips and uses {report['seeds']:,} relabeling seeds per family. "
        "The seeds reuse the same recordings.", "",
        "The December 10 delivery includes this reproducible development pack and its failed red-team results. "
        "Phase 2 requires independent expert gold, formal TEXT judging, a source-disjoint audio-model holdout, and publication sandbox validation.",
        "", "## Fixed submissions", "",
        "| Submission | P / 5 | N / 20 | C / 20 | X / 30 | H / 25 | Deducted | Proxy total | Redline | Result | Hits |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for name, item in report["baselines"].items():
        points = " | ".join(str(item[k]) for k in ("P", "N", "C", "X", "H", "deduction", "total"))
        lines.append(f"| {_LABELS[name]} | {points} | {item['comparison']} {item['redline']} | "
                     f"{'PASS' if item['passed'] else 'FAIL'} | `{item['bits']}` |")
    lines.extend([
        "", "Hits use P/N/C/X/H in each private row. L1 has 10 atoms / 40 points, L2 has 4 / 24, and L3 has 11 / 36.",
        "", "## Seed summaries", "",
        "| Family | Min | Mean | P95 | Max | First max seed | > 30 | > 5 | Result |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for mode, item in report["stress"].items():
        status = "FAIL" if f"max/{mode}" in report["failed_checks"] else "PASS"
        lines.append(f"| `{mode}` | {item['min']} | {item['mean']:.2f} | {item['p95']:.2f} | {item['max']} | "
                     f"{item['first_max']} | {item['over30']} | {item['over5']} | {status} |")
    lines.extend([
        "", "## Counterfactual PCM gains", "",
        "| Gain | Full | No score | No timbre | Chimera | Fingerprint | RMS, given applied gain | Peak dBFS |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, entry in report["counter"].items():
        totals = [str(entry["scores"][mode]["total"]) for mode in (*_DSP, "memory", "rms_known")]
        lines.append(f"| {name} | {' | '.join(totals)} | {entry['peak']:.4f} |")
    lines.extend([
        "", "Known-form replay enrolls the exact development clip signatures or full-precision RMS and the author response. "
        "The RMS gain replay also receives each applied gain.", "",
        "## Human micro-error fixtures", "", "| Row | P | N | C | X | H |", "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in v22.ROWS:
        values = [str(report["sensitivity"][f"{row}.{kind}"]) for kind in ("P", *v22.WEIGHTS)]
        lines.append(f"| {row} | {' | '.join(values)} |")
    lines.append("")
    for name, points in report["sensitivity"].items():
        if "." not in name:
            lines.append(f"- `{name}` scored {points}.")
    lines.extend(["", "## Failed checks", ""])
    lines.extend(f"- `{name}`" for name in report["failed_checks"])
    return "\n".join(lines) + "\n"


def run_v22_baselines(task_dir: str | Path, work_dir: str | Path | None, report_md: str | Path, *, seeds: int = 100) -> dict:
    if type(seeds) is not int or seeds < 1:
        raise ValueError("seeds must be a positive integer")
    task = load_v22_task(task_dir)
    roles = attack.public_roles(task.orders)
    public_groups = attack.public_groups(task.orders, roles)
    track_ids = task.manifest["track_ids"]
    tracks = {key: decode_v22_pcm(v22_asset(task.root, f"input/{token}.wav").read_bytes()) for key, token in track_ids.items()}

    # The frozen regression runs its fixed attacks under a second set of anonymous names.
    names = v22.public_ids(list(tracks), np.random.default_rng(v22.DEFAULT_FORM_SEED))
    ids = list(reversed(tracks))
    aliases = {token: key for key, token in names.items()}
    w = attack.mapped(tracks, names, ids)
    groups = attack.mapped({key: public_groups[token] for key, token in track_ids.items()}, names, ids)
    rec = attack.acoustic_records(w, groups)
    native, readings = attack.native_records(w, groups)
    sheets, bank, reference, rms_db = _fixed_sheets(task, tracks, w, groups, names, aliases, rec, native, readings)
    baselines = {}
    for name in _LABELS:
        result = _score(task, sheets[name], aliases, verbose=True)
        redline = _THRESHOLDS[name]
        comparison = "=" if name in ("gt", "gt_paraphrased", "negated_intervention") else ">=" if name == "micro_word" else "<="
        score = result["total"]
        passed = score == redline if comparison == "=" else score >= redline if comparison == ">=" else score <= redline
        baselines[name] = {**result, "score": score, "redline": redline, "comparison": comparison, "passed": passed}

    memory = v22.remap_submission(sheets["memory"], aliases)
    stress, trials, trial_bits, best = _seed_trials(task, ids, names, rec, native, readings, memory, seeds)
    counter, gain_runs = _gain_trials(task, tracks, names, aliases, ids, groups, bank, reference, rms_db)
    sensitivity = _human_errors(task)
    failures = _thresholds(baselines, stress, counter, sensitivity)
    report = {
        "schema_version": v22.SCHEMA_VERSION, "status": "FAIL" if failures else "PASS", "passed": not failures,
        "judge_mode": "proxy_simulated", "seeds": seeds, "form_seed": task.manifest["form_seed"],
        "baselines": baselines, "stress": stress, "trials": trials, "trial_bits": trial_bits, "best": best,
        "counter": counter, "gain_runs": gain_runs, "sensitivity": sensitivity, "failed_checks": failures,
        "metrics": _physical_metrics(tracks, names, rec, native), "rms_range_db": float(np.ptp(list(rms_db.values()))),
        "manifest_sha256": task.manifest["manifest_sha256"], "frozen_manifest_sha256": v22.FROZEN_MANIFEST_SHA256,
        "judge_prompt_sha256": task.rubric["judge_prompt_sha256"],
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                        "soundfile": sf.__version__, "libsndfile": sf.__libsndfile_version__},
    }
    path = Path(report_md)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_markdown(report), encoding="utf-8", newline="\n")
    _write_json(path.with_suffix(".json"), report)
    if work_dir is not None:
        work = Path(work_dir)
        work.mkdir(parents=True, exist_ok=True)
        for name, entry in baselines.items():
            _write_json(work / f"{name}.json", entry["submission"])
        for name, entry in best.items():
            _write_json(work / f"best_{name}.json", entry["result"]["submission"])
    return report
