"""Build the public task and private provenance from staged VocalSet WAVs."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d

from .audio_ops import (
    MIX_RMS_DBFS, MIX_SECONDS, PCM_STEP, PEAK_DBFS, SAMPLE_RATE, SUBTYPE, SourceLedger,
    apply_fades, apply_master_fir, check_task_audio, crossfade, dbfs, envelope_modulation, frames, gain,
    level, measure_pitch_note, normalize_peak, rms, verify_anchor_competition,
)
from .eval_u2 import evaluate_answer
from .schemas import (
    BENCHMARK_VERSION, EVENT_TRACK, EVENT_TRACK_SECONDS, TASK_TYPE, WINDOW_TRACK,
    WINDOW_TRACK_SECONDS, build_answer_contract, build_rubric, validate_submission, write_json,
)
from .u2_spec import (
    Clip, MIX_SPECS, PART_C_GT, SCENE_01_ANCHORS, SCENE_01_BED_CLIPS, SCENE_01_DECOYS,
    SCENE_01_SEGMENTS, SCENE_02_BED_CLIPS, SELECTED_MIX, UNSAFE_MIXES, WINDOW_SPECS,
    MixSpec, render_prompt_md,
)

DEFAULT_STAGING_DIR = Path("staging_vocalset/FULL")
DEFAULT_TASK_DIR = Path("u2_vocal_qc")

def build_mix(ledger: SourceLedger, spec: MixSpec) -> np.ndarray:
    n = frames(MIX_SECONDS)
    lead = apply_fades(ledger.read(spec.id, "lead", spec.lead)[:n])
    backing = np.zeros(n, dtype=np.float64)
    for idx, (w, clip) in enumerate(spec.backing, 1):
        part = apply_fades(ledger.read(spec.id, f"backing_{idx}", clip)[:n])
        backing += level(part, w)
    backing = level(backing, rms(lead) / gain(spec.lbr_db))
    mixed = apply_master_fir(lead + backing)
    return level(mixed, gain(MIX_RMS_DBFS))


def build_bed(ledger: SourceLedger, track_id: str, clips: tuple[Clip, ...], target_sec: float, join_sec: float = 0.25) -> np.ndarray:
    parts = [level(ledger.read(track_id, f"bed_{i}", c), 1.0) for i, c in enumerate(clips, 1)]
    joined = crossfade(parts, join_sec)
    n = frames(target_sec)
    bed = apply_fades(joined[:n], 0.03)
    win = frames(1.5)
    sq = uniform_filter1d(bed ** 2, size=win, mode="nearest")
    loc_rms = np.sqrt(np.maximum(sq, 1e-12))
    med = float(np.median(loc_rms))
    g = np.clip(med / loc_rms, gain(-3.0), gain(3.0))
    return bed * g


def build_scene_01(ledger: SourceLedger):
    ov_sec = 0.14
    parts = []
    ev_spans: dict[str, dict] = {}
    t = 0.0
    for idx, (gid, label, diff, anchor_id, dur_net, clip) in enumerate(SCENE_01_SEGMENTS):
        seg = ledger.read(EVENT_TRACK, f"lead_{idx:02d}_{gid or 'st'}", clip)
        need = frames(dur_net + (ov_sec if idx < len(SCENE_01_SEGMENTS) - 1 else 0.0))
        if len(seg) < need:
            raise ValueError(f"scene_01 seg {idx} ({clip.rel}) too short: {len(seg)} < {need}")
        parts.append(level(seg[:need], 1.0))
        if gid is not None:
            if gid not in ev_spans:
                ev_spans[gid] = {
                    "track_id": EVENT_TRACK, "start_sec": round(t, 2), "end_sec": round(t + dur_net, 2),
                    "event_type": label, "difficulty": diff, "anchor_id": anchor_id,
                }
            else:
                ev_spans[gid]["end_sec"] = round(t + dur_net, 2)
        t += dur_net
    events_gt = list(ev_spans.values())
    lead = crossfade(parts, ov_sec)
    assert len(lead) == frames(EVENT_TRACK_SECONDS)

    for ev in events_gt:
        if ev["anchor_id"]:
            s0, s1 = frames(ev["start_sec"]), frames(ev["end_sec"])
            p = measure_pitch_note(lead[s0:s1], SAMPLE_RATE)
            ev.update(pitch_note=p["pitch_note"], gt_midi=p["gt_midi"], f0_hz=p["f0_hz"])

    # ZERO annotation-driven bed ducking! Constant uniform bed at -5.0 dB below lead.
    bed = build_bed(ledger, EVENT_TRACK, SCENE_01_BED_CLIPS, EVENT_TRACK_SECONDS)
    bed = level(bed, rms(lead) / gain(5.0))

    overlay = np.zeros_like(lead)
    decoys_gt = []
    for decoy_id, d0, d1, clips in SCENE_01_DECOYS:
        s0, s1 = frames(d0), frames(d1)
        L = s1 - s0
        acc = np.zeros(L, dtype=np.float64)
        for ci, clip in enumerate(clips, 1):
            p = apply_fades(ledger.read(EVENT_TRACK, f"{decoy_id}_{ci}", clip)[:L], 0.12)
            acc += level(p, 1.0)
        # +0.5 dB overlay relative to local lead (matches apau_dizi_pack)
        overlay[s0:s1] += level(acc, rms(lead[s0:s1]) * gain(0.5))
        decoys_gt.append({
            "track_id": EVENT_TRACK, "decoy_id": decoy_id,
            "start_sec": d0, "end_sec": d1,
            "active_level_db": round(dbfs(rms(overlay[s0:s1]) / rms(lead[s0:s1])), 2),
        })

    for ev in events_gt:
        aid = ev["anchor_id"]
        if not aid:
            continue
        a0, a1, clip = SCENE_01_ANCHORS[aid]
        s0, s1 = frames(a0), frames(a1)
        L = s1 - s0
        stem = apply_fades(ledger.read(EVENT_TRACK, aid, clip)[:L], 0.08)
        b_pitch = measure_pitch_note(stem, SAMPLE_RATE)["gt_midi"]
        comp = verify_anchor_competition(aid, stem, ev["gt_midi"], b_pitch)
        # The -3.5 dB competing overlay and the fixed bed keep local LBR at least +1.0 dB.
        overlay[s0:s1] += level(stem, rms(lead[s0:s1]) * gain(-3.5))
        ev["anchor_competition"] = comp

    backing = bed + overlay
    for ev in events_gt:
        s0, s1 = frames(ev["start_sec"]), frames(ev["end_sec"])
        ev["local_lbr_db"] = round(dbfs(rms(lead[s0:s1]) / rms(backing[s0:s1])), 2)
        if ev["local_lbr_db"] < 1.0:
            raise ValueError(f"Event LBR too low without ducking: {ev}")

    mixed = normalize_peak(apply_fades(apply_master_fir(lead + backing), 0.02))
    return mixed, events_gt, decoys_gt


def build_scene_02(ledger: SourceLedger):
    """Symmetric 5.50 s phrase mixing: BOTH lead and backing_overlay span [start-1.0, end+1.0] identically!"""
    bed = build_bed(ledger, WINDOW_TRACK, SCENE_02_BED_CLIPS, WINDOW_TRACK_SECONDS)
    phrase_mix = np.zeros_like(bed)
    bed_outside = bed.copy()
    margin = frames(1.0)
    win_stats = {}

    for w in WINDOW_SPECS:
        begin, end = frames(w.start - 1.0), frames(w.end + 1.0)
        L = end - begin
        ctr = slice(margin, L - margin)
        lead = apply_fades(ledger.read(WINDOW_TRACK, f"{w.id}_lead", w.lead)[:L], 0.20)
        if len(lead) != L:
            raise ValueError(f"{w.id} lead too short: {len(lead)} vs {L}")
        over = apply_fades(ledger.read(WINDOW_TRACK, f"{w.id}_over", w.backing_overlay)[:L], 0.20)
        if len(over) != L:
            raise ValueError(f"{w.id} backing overlay too short: {len(over)} vs {L}")
        backing_bed = bed[begin:end].copy()
        # Calibrate scalar gains in the delivered (post-master-FIR) center domain so the delivered
        # scene_02.wav achieves EXACT overlay/bed == 1.150000 and LBR == +2.500000 dB after mastering!
        bed_f_rms = rms(apply_master_fir(backing_bed)[ctr])
        over_f_rms = rms(apply_master_fir(over)[ctr])
        if not math.isfinite(over_f_rms) or over_f_rms <= 0:
            raise ValueError(f"{w.id} silent overlay center")
        over_scaled = over * (w.overlay_ratio * bed_f_rms / over_f_rms)
        delivered_overlay_ratio = rms(apply_master_fir(over_scaled)[ctr]) / bed_f_rms
        if abs(delivered_overlay_ratio - w.overlay_ratio) > 1e-6:
            raise ValueError(f"{w.id} delivered overlay parity drift: {delivered_overlay_ratio:.8f} vs {w.overlay_ratio}")
        backing = backing_bed + over_scaled
        backing_f_rms = rms(apply_master_fir(backing)[ctr])
        lead_f_rms = rms(apply_master_fir(lead)[ctr])
        lead *= gain(2.5) * backing_f_rms / lead_f_rms
        local_lbr = dbfs(rms(apply_master_fir(lead)[ctr]) / backing_f_rms)
        if abs(local_lbr - 2.5) > 1e-6:
            raise ValueError(f"{w.id} delivered LBR drift: {local_lbr:.8f}")
        # Equal fade envelope applied identically to BOTH lead and backing across the outer 0.25 s!
        edge = frames(0.25)
        e_in = np.sin(np.linspace(0, np.pi / 2, edge)) ** 2
        tmask = np.concatenate([e_in, np.ones(L - 2 * edge), e_in[::-1]])
        pgain = gain(MIX_RMS_DBFS) / rms(apply_master_fir(lead + backing)[ctr])
        phrase_mix[begin:end] = (lead + backing) * tmask * pgain
        bed_outside[begin:end] *= (1.0 - tmask)
        win_stats[w.id] = {
            "local_lbr_db": round(local_lbr, 6),
            "center_overlay_to_bed_ratio": round(delivered_overlay_ratio, 6),
        }

    ceiling = gain(PEAK_DBFS) - PCM_STEP
    active = np.abs(bed_outside) > 1e-12
    limits = (ceiling - np.sign(bed_outside[active]) * phrase_mix[active]) / np.abs(bed_outside[active])
    final = normalize_peak(apply_master_fir(phrase_mix + float(np.min(limits)) * bed_outside))
    for w in WINDOW_SPECS:
        s0, s1 = frames(w.start), frames(w.end)
        win_stats[w.id]["rms_dbfs"] = round(dbfs(rms(final[s0:s1])), 3)
        if abs(win_stats[w.id]["rms_dbfs"] - MIX_RMS_DBFS) > 0.20:
            raise ValueError(f"{w.id} RMS drift: {win_stats[w.id]}")
    return final, win_stats


_EVENT_EVIDENCE = {
    "唇颤音": "前景音色上有密集、周期性的双唇气流脉冲。",
    "气泡音": "前景声线出现低频、粗糙、断续的声门颗粒。",
    "持续气声": "连续呼气噪声占主导，前景声线柔和虚化。",
    "二音颤音": "前景旋律在两个离散音高间快速交替。",
    "音高震音": "可跟随的前景声线围绕中心音高作圆润的周期起伏。",
}
_PART_C_RATIONALES = {
    "q1": "mix_03 的前景主唱稳定圆润地颤动，同时可跟随另一声部的快速唇颤颗粒，符合放行标准。",
    "q2": "scene_01 的 4.50–6.85 秒前景声线保持平直，快速脉冲来自伴唱。tw_01 与 tw_03 中，主唱连续可跟随，伴唱分别有气泡音及唇颤音。",
    "q3": "mix_01 的平稳厚和声与 mix_06 的快速颗粒层都压低了可跟随的主唱线条。各轨总线 RMS 相同，频谱取决于所有声部叠加。应调整主伴比例后复听。",
    "q4": "tw_01 的伴唱气泡音可与 tw_04 的主唱气泡音对照，tw_03 的伴唱唇颤可与 tw_02 的主唱唇颤对照。scene_01 的 7.15–9.20 和 14.60–16.75 秒变化随前景声线。总线的颗粒和脉冲须沿各声线跟听归属。",
    "q5": "scene_01 的 9.20–10.50、22.30–24.50 和 32.30–34.45 秒应沿前景主唱核验 F#3、B3 和 F4。mix_01 与 mix_06 应调整比例重混，mix_02、mix_04 和 mix_05 应重选主唱素材。",
}


def _ground_truth(events: list[dict]) -> dict:
    return {
        "task_type": TASK_TYPE,
        "part_a": {
            "selected_mix": SELECTED_MIX, "unsafe_mixes": sorted(UNSAFE_MIXES),
            "mix_assessments": [
                {"mix_id": m.id, "verdict": m.verdict, "disposition": m.disposition,
                 "lead_prominence": m.prominence, "backing_confounder": m.confounder, "evidence": m.evidence}
                for m in MIX_SPECS
            ],
        },
        "part_b": {
            "events": events,
            "technique_windows": [
                {"track_id": WINDOW_TRACK, "window_id": w.id, "technique": w.label, "dsp_trap_note": w.evidence}
                for w in WINDOW_SPECS
            ],
        },
        "part_c_decisions": PART_C_GT,
    }


def _ground_truth_submission(truth: dict) -> dict:
    events = []
    for event in truth["part_b"]["events"]:
        row = {key: event[key] for key in ("track_id", "start_sec", "end_sec", "event_type")}
        row["evidence"] = _EVENT_EVIDENCE[event["event_type"]]
        if "pitch_note" in event:
            row["pitch_note"] = event["pitch_note"]
            row["evidence"] += f"主唱持续音的中位音高对应 {event['pitch_note']}。"
        events.append(row)
    return {
        "part_a": {"selected_mix": SELECTED_MIX, "mix_assessments": truth["part_a"]["mix_assessments"]},
        "part_b": {"events": events, "technique_windows": truth["part_b"]["technique_windows"]},
        "part_c_decisions": PART_C_GT,
        "part_c_rationales": _PART_C_RATIONALES,
    }


def _render_credits(file_count: int, interval_count: int) -> str:
    return f"""# VocalSet license and credits

The WAV files in `input/` are adapted from **VocalSet** by Julia Wilkins, Prem Seetharaman, Alison Wahl, and Bryan Pardo (ISMIR 2018). [VocalSet on Zenodo](https://doi.org/10.5281/zenodo.1193957) · [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)

The eight mixes use {file_count} VocalSet source WAVs and {interval_count} disjoint source intervals. Every vocal sound comes from native recordings. The mix uses excerpting, mono downmixing, sample-rate conversion, level changes, crossfading, layering, mastering, and PCM encoding. It contains zero synthetic vocal defects, pitch shifts, or generated vocal layers.

The private source manifest records the relative source paths, SHA-256 hashes, and sample intervals. The software license is in the repository's `LICENSE`.
"""


_TASK_MD = """# U2-Vocal v3.0

Polyphonic Lead & Backing Vocal Mix QC & Cross-Voice Source Attribution.

Distribute the [audition materials](input/prompt.md), the eight WAVs and public JSON files in `input/`, and the [audio credits](LICENSE_AND_CREDITS.md) together. Submit standalone JSON or a Markdown report with a fenced JSON object under the heading `定量结果`.

The scoring materials in `private/` include the source manifest, rubric, decoys and reference answer.
"""


def _render_gt_report(truth: dict, audio: dict, window_stats: dict, source_counts: dict, score: dict) -> str:
    lines = [
        "# U2-Vocal v3.0 reference verification", "",
        f"Ground truth scored **{score['final_score']:.2f}/100** with simulated judges.",
        f"SourceLedger verified {source_counts['intervals']} disjoint intervals across "
        f"{source_counts['files']} files and SHA-256 hashes.", "",
        f"All {len(audio['files'])} WAVs are 48 kHz mono PCM_24, totaling {audio['total_duration_sec']:.2f} s.",
        f"The {audio['band_sweep']['band_count']}-band sweep had "
        f"{audio['band_sweep']['w1024_w8192_perfect_count']} perfect W1024–W8192 separators.", "",
        "| Track | Duration (s) | Peak (dBFS) | RMS (dBFS) |",
        "| --- | ---: | ---: | ---: |",
    ]
    lines.extend(f"| {name} | {row['duration_sec']:.2f} | {row['peak_dbfs']:.3f} | {row['rms_dbfs']:.3f} |"
                 for name, row in audio["files"].items())
    lines.extend(["", "## Core masking AUCs", ""])
    lines.extend(f"- `{feature}` = {value:.3f}" for feature, value in audio["masking_aucs"].items())
    lines.extend(["", "## Lead events", "",
                  "| Start–end (s) | Technique | Tier | Pitch | LBR (dB) |",
                  "| --- | --- | --- | --- | ---: |"])
    for event in truth["part_b"]["events"]:
        lines.append(f"| {event['start_sec']:.2f}–{event['end_sec']:.2f} | {event['event_type']} | "
                     f"{event['difficulty']} | {event.get('pitch_note', '—')} | {event['local_lbr_db']:+.2f} |")
    lines.extend(["", "## Window centers", "",
                  "| Window | Attribution | Encoded RMS (dBFS) | Mastered stem LBR (dB) | Overlay / bed |",
                  "| --- | --- | ---: | ---: | ---: |"])
    for window in WINDOW_SPECS:
        stats = window_stats[window.id]
        lines.append(f"| {window.id} | {window.label} | {audio['window_center_rms_dbfs'][window.id]:.6f} | "
                     f"{stats['local_lbr_db']:+.6f} | {stats['center_overlay_to_bed_ratio']:.6f} |")
    lines.extend(["", "[Source intervals and mastering diagnostics](source_manifest.json) · "
                  "[Decoy intervals](decoys.csv) · [Rubric](rubric.json)"])
    return "\n".join(lines) + "\n"


def _assemble(staging_dir: Path, build_dir: Path) -> dict:
    input_dir, private = build_dir / "input", build_dir / "private"
    input_dir.mkdir(parents=True)
    private.mkdir()
    ledger = SourceLedger(staging_dir)
    for mix in MIX_SPECS:
        sf.write(input_dir / f"{mix.id}.wav", build_mix(ledger, mix), SAMPLE_RATE, format="WAV", subtype=SUBTYPE)
    scene_01, events, decoys = build_scene_01(ledger)
    sf.write(input_dir / f"{EVENT_TRACK}.wav", scene_01, SAMPLE_RATE, format="WAV", subtype=SUBTYPE)
    scene_02, window_stats = build_scene_02(ledger)
    sf.write(input_dir / f"{WINDOW_TRACK}.wav", scene_02, SAMPLE_RATE, format="WAV", subtype=SUBTYPE)
    for window in WINDOW_SPECS:
        start, end = frames(window.start), frames(window.end)
        margin = frames(1.0)
        parts = {"pre": scene_02[start - margin:start], "center": scene_02[start:end],
                 "post": scene_02[end:end + margin]}
        modulation = {}
        for name, samples in parts.items():
            peak, concentration, depth = envelope_modulation(samples, SAMPLE_RATE, 14, 38)
            modulation[name] = {"peak_hz": peak, "concentration": concentration, "depth": depth}
        window_stats[window.id]["am_14_38_hz"] = modulation

    audio = check_task_audio(build_dir)
    if not audio["ok"]:
        raise ValueError("Built audio failed validation: " + "; ".join(audio["errors"]))
    source_counts = {"files": len(ledger.files), "intervals": len(ledger.intervals),
                     "distinct_sha256": len(ledger.by_hash)}
    if source_counts != {"files": 44, "intervals": 81, "distinct_sha256": 44}:
        raise ValueError(f"Unexpected source provenance: {source_counts}")
    truth = _ground_truth(events)
    answer = _ground_truth_submission(truth)
    errors = validate_submission(answer)
    if errors:
        raise ValueError("Invalid reference answer: " + "; ".join(errors))
    score = evaluate_answer(answer, truth, decoys, simulate_judges=True)
    if score["final_score"] != 100.0:
        raise ValueError(f"Reference answer scored {score['final_score']} instead of 100.0")

    (input_dir / "prompt.md").write_text(render_prompt_md(), encoding="utf-8", newline="\n")
    write_json(input_dir / "answer_contract.json", build_answer_contract())
    write_json(input_dir / "technique_windows.json", [
        {"track_id": WINDOW_TRACK, "window_id": w.id, "start_sec": w.start, "end_sec": w.end}
        for w in WINDOW_SPECS
    ])
    write_json(private / "ground_truth.json", truth)
    write_json(private / "gt_submission.json", answer)
    write_json(private / "rubric.json", build_rubric())
    with (private / "decoys.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(decoys[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(decoys)
    write_json(private / "source_manifest.json", {
        "task_type": TASK_TYPE, "benchmark_version": BENCHMARK_VERSION, "license": "CC BY 4.0",
        "files": sorted(ledger.files.values(), key=lambda item: item["path"]), "intervals": ledger.intervals,
        "source_counts": source_counts,
        "build_diagnostics": {
            "audio": audio, "scene_02_windows": window_stats,
            "pitch_anchors": {e["anchor_id"]: e["anchor_competition"] for e in events if e["anchor_id"]},
        },
    })
    (private / "gt_report.md").write_text(_render_gt_report(truth, audio, window_stats, source_counts, score),
                                          encoding="utf-8", newline="\n")
    (build_dir / "LICENSE_AND_CREDITS.md").write_text(_render_credits(len(ledger.files), len(ledger.intervals)),
                                                    encoding="utf-8", newline="\n")
    (build_dir / "TASK.md").write_text(_TASK_MD, encoding="utf-8", newline="\n")
    return {"status": "OK", "ground_truth_score": score["final_score"], "source_counts": source_counts,
            "audio": audio}


def _publish(build_dir: Path, out: Path, workspace: Path) -> None:
    lock = out.with_name(f".{out.name}.publish")
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise RuntimeError(f"Task publication is locked at {lock.relative_to(workspace).as_posix()}") from exc
    backup = lock / "previous-task"
    try:
        if out.exists():
            if not out.is_dir() or (
                any(out.iterdir()) and not ((out / "input" / "prompt.md").is_file() and (out / "private").is_dir())
            ):
                raise ValueError("The output already exists and is neither an empty directory nor a U2 task")
            out.rename(backup)
        try:
            build_dir.rename(out)
        except OSError:
            if backup.exists():
                try:
                    backup.rename(out)
                except OSError as exc:
                    raise RuntimeError(
                        f"Previous task preserved at {backup.relative_to(workspace).as_posix()}"
                    ) from exc
            raise
        if backup.exists():
            if not backup.resolve().is_relative_to(lock.resolve()):
                raise ValueError("Previous task path escaped its backup directory")
            shutil.rmtree(backup)
    finally:
        if not backup.exists():
            lock.rmdir()


def build_u2_task(staging_dir: Path = DEFAULT_STAGING_DIR, out_dir: Path = DEFAULT_TASK_DIR) -> dict:
    """Validate a fresh build before replacing the old task directory."""
    workspace = Path(__file__).resolve().parent.parent
    staging = Path(staging_dir).resolve()
    out = Path(out_dir).resolve()
    protected = (workspace / "staging_vocalset", workspace / "apau_vocal", workspace / "tests", staging)
    if (out == workspace or not out.is_relative_to(workspace)
            or out.relative_to(workspace).parts[0].startswith(".")
            or any(out.is_relative_to(path) or path.is_relative_to(out) for path in protected)):
        raise ValueError("Choose an output directory inside the workspace and outside source and staging directories")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".build-u2-", dir=out.parent) as tmp:
        build_dir = Path(tmp) / "new-task"
        report = _assemble(staging, build_dir)
        _publish(build_dir, out, workspace)
    return {**report, "out_dir": out.relative_to(workspace).as_posix()}
