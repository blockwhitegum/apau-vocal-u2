"""Assemble the frozen real-audio U2 task from its local VocalSet excerpts."""

from __future__ import annotations

import csv
import io
import json
import math
import shutil
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly
from scipy.special import expit

from . import chimera_dsp as dsp
from . import v22_spec as v22
from .audio_ops import (
    WAV_SAMPLE_RATE, active_rms_v22, apply_nasal_coupling, check_task_audio, encode_v22_pcm,
    measure_v22_audio, read_mono, sample_peak_dbfs, sequence_clips, write_wav_24bit_48k,
)
from .baselines import build_gt_submission
from .schemas import (
    LEGACY_SCHEMA_VERSION, TAKE_IDS, TRACK_IDS, build_u2_rubric_skeleton, build_v22_rubric,
    load_part_c_anchors, note_name_from_midi, v22_artifact_hashes, v22_reference_atoms,
)
from .u2_task_text import (
    BREATHINESS_ORDER, CREDITS, DRIVE_ORDER, V22_CREDITS, WINDOW_IDS, answer_contract, gt_report, part_a_truth,
    part_c_anchors, prompt, v22_answer_contract, v22_gt_report, v22_orders, v22_prompt,
)


WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_VOCALSET_DIR = WORKSPACE / "staging_vocalset" / "FULL"
DEFAULT_TASK_DIR = WORKSPACE / "u2_vocal_qc"
TASK_ID = "apau_u2_vocal_qc_01"
RATE = WAV_SAMPLE_RATE
EDGE = 0.025
GAP = 0.55
PEAK_TARGET = -1.10
PITCH_FRAME_SAMPLES = round(RATE * dsp.HOP / dsp.FS)
MALE_MODAL_PITCH_HZ = (110, 410)
EVENT_FIELDS = ("track_id", "start_sec", "end_sec", "event_type", "pitch_note", "severity", "evidence", "difficulty", "event_id")
DECOY_FIELDS = ("track_id", "start_sec", "end_sec", "decoy_type")


@dataclass
class Clip:
    clip_id: str
    samples: NDArray[np.float64]
    operations: list[dict] = field(default_factory=list)
    placements: dict[str, dict] = field(default_factory=dict)


def _range(start: int, end: int) -> dict:
    return {"start_sample": start, "end_sample": end, "start_sec": start / RATE, "end_sec": end / RATE}


def _cut(root: Path, clip_id: str, relative_path: str, start_sec: float, end_sec: float) -> Clip:
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"VocalSet source is outside the staging directory: {relative_path}")
    with sf.SoundFile(path) as source:
        fs = source.samplerate
        start, end = round(start_sec * fs), round(end_sec * fs)
        if end > source.frames:
            raise ValueError(f"{path.name} ends before the locked slice at {end_sec:g}s")
        source.seek(start)
        samples = source.read(end - start, dtype="float64", always_2d=True).mean(axis=1)
        operation = {
            "op": "vocalset_slice", "path": path.relative_to(WORKSPACE).as_posix(),
            "source_start_sec": start_sec, "source_end_sec": end_sec, "source_sample_rate": fs,
            "source_start_sample": start, "source_end_sample": end, "source_channels": source.channels,
            "source_subtype": source.subtype,
        }
    divisor = math.gcd(fs, RATE)
    up, down = RATE // divisor, fs // divisor
    if up != down:
        samples = resample_poly(samples, up, down)
    frames = round(end_sec * RATE) - round(start_sec * RATE)
    if len(samples) < frames or not np.isfinite(samples).all():
        raise ValueError(f"{path.name} has incomplete or invalid audio for {clip_id}")
    return Clip(clip_id, samples[:frames], [operation, {"op": "polyphase_resample", "up": up, "down": down, "frames": frames}])


def _silence(clip_id: str, seconds: float) -> Clip:
    frames = round(seconds * RATE)
    return Clip(clip_id, np.zeros(frames), [{"op": "digital_silence", "frames": frames}])


def _sequence(clip_id: str, *parts: Clip, crossfade_ms: float = 0.0) -> Clip:
    audio, ledger = sequence_clips(((part.clip_id, part.samples) for part in parts), RATE, crossfade_ms=crossfade_ms)
    clip = Clip(clip_id, audio, [{"op": "sequence_clips", "cosine_crossfade_ms": crossfade_ms}])
    for part, placement in zip(parts, ledger):
        offset = placement["start_sample"]
        clip.placements[part.clip_id] = {**placement, "parent_id": clip_id, "operations": part.operations}
        for name, child in part.placements.items():
            clip.placements[name] = {**child, **_range(offset + child["start_sample"], offset + child["end_sample"])}
    return clip


def _voice_crack(name: str, before: Clip, after: Clip) -> Clip:
    clip = _sequence(name, before, after, crossfade_ms=35.0)
    overlap = clip.placements[after.clip_id]
    start, frames = overlap["start_sample"], overlap["crossfade_samples"]
    end = start + frames
    # One smooth attenuation cycle over the overlap, reaching 0.20 exactly at the splice center.
    clip.samples[start:end] *= 0.20 + 0.80 * np.cos(np.pi * np.arange(frames) / frames) ** 2
    clip.placements[f"{name}_dip"] = {
        "clip_id": f"{name}_dip", "parent_id": name, **_range(start, end),
        "operations": [{"op": "cosine_dip", "duration_ms": 35.0, "minimum_gain": 0.20}],
    }
    return clip


def _fade(clip: Clip, head: float = EDGE, tail: float = EDGE) -> Clip:
    for view, length in ((clip.samples, head), (clip.samples[::-1], tail)):
        if length:
            frames = round(length * RATE)
            view[:frames] *= 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, frames))
    clip.operations.append({"op": "cosine_edge_fade", "head_sec": head, "tail_sec": tail})
    return clip


def _activity(samples: NDArray[np.float64]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use 20 ms blocks within 30 dB of the local 95th percentile for active RMS and boundaries."""
    starts = np.arange(0, len(samples), RATE // 50)
    ends = np.minimum(starts + RATE // 50, len(samples))
    power = np.add.reduceat(samples**2, starts) / (ends - starts)
    active = power > np.percentile(power, 95) * 1e-3
    return starts[active], ends[active], power[active]


def _active_rms(samples: NDArray[np.float64]) -> float:
    starts, ends, power = _activity(samples)
    if not power.size:
        raise ValueError("No active audio in VocalSet excerpt")
    return 10.0 * math.log10(np.average(power, weights=ends - starts))


def _peak(samples: NDArray[np.float64]) -> float:
    return 20.0 * math.log10(np.max(np.abs(samples)))


def _level(clip: Clip, target: float) -> Clip:
    before, peak = _active_rms(clip.samples), _peak(clip.samples)
    gain = min(target - before, PEAK_TARGET - peak)
    clip.samples *= 10**(gain / 20.0)
    clip.operations.append({
        "op": "active_rms_gain", "active_rms_before_dbfs": before, "peak_before_dbfs": peak,
        "target_dbfs": target, "peak_limit_dbfs": PEAK_TARGET,
        "gain_db": gain, "active_rms_after_dbfs": _active_rms(clip.samples),
    })
    return clip


def _nasal(clip: Clip, strength: float) -> Clip:
    clip.samples = apply_nasal_coupling(clip.samples, RATE, strength=strength)
    clip.operations.append({"op": "apply_nasal_coupling", "strength": strength})
    return clip


def _pitch_trend(f0: np.ndarray) -> np.ndarray:
    voiced = np.flatnonzero(f0 > 0)
    if not voiced.size:
        raise ValueError("No steady vowel for pitch-sag analysis")
    log_f0 = np.interp(np.arange(f0.size), voiced, np.log2(f0[voiced].astype(np.float64)))
    return gaussian_filter1d(log_f0, sigma=0.12 / (dsp.HOP / dsp.FS))


def _sag(clip: Clip) -> Clip:
    sample = np.arange(len(clip.samples))
    t = sample / RATE
    progress = np.clip((t - 0.55) / 1.65, 0.0, 1.0)
    curve = progress**2 * (3.0 - 2.0 * progress)
    nominal_rate = np.exp2(-95.0 * curve / 1200.0)
    nominal_position = cumulative_trapezoid(nominal_rate, initial=0.0)

    # The original vowel already drifts. Remove the slow native offset from the
    # target trajectory, keeping the original vibrato and the first 0.55 s intact.
    native = dsp.track_pitch(dsp.resample(clip.samples, RATE, dsp.FS))
    trend = _pitch_trend(native.f0)
    initial = np.median(trend[15:55])
    held_positions = nominal_position[round(2.20 * RATE):round(2.55 * RATE)] / PITCH_FRAME_SAMPLES
    native_held = np.median(np.interp(held_positions, np.arange(trend.size), trend))
    native_drift = float(1200 * (native_held - initial))
    correction = np.exp2(-native_drift * curve / 1200.0)
    positions = cumulative_trapezoid(nominal_rate * correction, initial=0.0)
    clip.samples = CubicSpline(sample, clip.samples, extrapolate=False)(positions)
    clip.operations.append({
        "op": "cubic_spline_time_warp", "steady_sec": 0.55, "ramp_sec": 1.65, "held_sec": 0.40,
        "curve": "smoothstep 3u^2 - 2u^3 in cents, integrated playback rate",
        "sag_target_cents": -95.0, "source_drift_cents": native_drift, "source_drift_compensation_cents": -native_drift,
        "nominal_held_rate": float(nominal_rate[-1]), "effective_held_rate": float((nominal_rate * correction)[-1]),
        "last_input_sample_position": float(positions[-1]),
    })
    return clip


def _assemble(root: Path) -> list[Clip]:
    def male(clip_id: str, member: str, start: float, end: float) -> Clip:
        return _cut(root, clip_id, f"male1/{member}.wav", start, end)

    def female(clip_id: str, member: str, start: float, end: float) -> Clip:
        return _cut(root, clip_id, f"female1/{member}.wav", start, end)

    take_01 = _level(_fade(male("take_01", "arpeggios/breathy/m1_arpeggios_breathy_a", 0.15, 10.65)), -20.0)
    nasal_forte = _level(_fade(_nasal(male("nasal_forte", "long_tones/forte/m1_long_forte_a", 3.55, 9.85), 1.20)), -18.5)
    take_02 = _sequence("take_02", _silence("head_pad", 0.25), nasal_forte, _silence("tail_pad", 0.25))
    take_03 = _level(_fade(male("take_03", "arpeggios/vocal_fry/m1_arpeggios_vocal_fry_a", 0.25, 10.75)), -18.5)
    take_04 = _level(_fade(male("take_04", "arpeggios/slow_forte/m1_arpeggios_c_slow_forte_a", 0.35, 9.35)), -18.5)
    belt = _level(male("belt", "scales/belt/m1_scales_belt_a", 0.45, 3.15), -17.5)
    falsetto = _level(male("falsetto_flip", "long_tones/pp/m1_long_pp_a", 5.05, 7.85), -20.5)
    tail = _level(male("breathy_tail", "scales/breathy/m1_scales_breathy_a", 6.40, 8.60), -19.5)
    take_05 = _level(_fade(_sequence("take_05", _voice_crack("take_05_crack", belt, falsetto), tail, crossfade_ms=30)), -18.5)
    take_06 = _level(_fade(male("take_06", "arpeggios/slow_piano/m1_arpeggios_c_slow_piano_a", 0.30, 10.30)), -21.0)

    def puts_phrases(track_id: str, *phrases: Clip) -> Clip:
        parts = [phrases[0]]
        for i, phrase in enumerate(phrases[1:], 1):
            parts += [_silence(f"gap_{i}", GAP), phrase]
        return _sequence(track_id, *parts)

    vibrato = male("vibrato", "scales/vibrato/m1_scales_vibrato_a", 4.65, 10.10)
    _level(_fade(_fade(vibrato, head=0, tail=0.65)), -18.5)
    messa = "long_tones/messa/m1_long_messa_a"
    build_up = _sequence(
        "build_up", _level(male("messa_build", messa, 5.05, 8.10), -18.5),
        _level(male("messa_high", messa, 9.55, 10.85), -18.5), crossfade_ms=30,
    )
    collapse = _level(male("collapse", "scales/breathy/m1_scales_breathy_a", 3.20, 6.20), -21.0)
    break_phrase = _fade(_voice_crack("phrase_01_crack", build_up, collapse))
    straight = "long_tones/straight/m1_long_straight_a"
    fry_phrase = _fade(_sequence(
        "fry_phrase", _level(male("clean_lead", straight, 3.65, 5.25), -18.5),
        _level(male("strain_fry", "scales/vocal_fry/m1_scales_vocal_fry_e", 0.65, 2.95), -18.5),
        _level(male("clean_recovery", straight, 5.55, 7.05), -18.5), crossfade_ms=30,
    ))
    pp = male("pianissimo", "long_tones/pp/m1_long_pp_a", 2.10, 6.10)
    _level(_fade(_fade(pp, head=0, tail=0.65)), -22.5)
    phrase_01 = puts_phrases("phrase_01", vibrato, break_phrase, fry_phrase, pp)

    ee = _level(_fade(female("vowel_i", "arpeggios/straight/f1_arpeggios_straight_i", 0.35, 5.25)), -18.5)
    oo = _level(_fade(female("vowel_u", "arpeggios/straight/f1_arpeggios_straight_u", 0.45, 5.35)), -18.5)
    nasal = _level(_fade(_nasal(female("nasal", "scales/straight/f1_scales_straight_a", 2.80, 6.80), 1.25)), -18.5)
    ah = _level(_fade(female("belt_a", "arpeggios/belt/f1_arpeggios_belt_c_a", 0.35, 4.55)), -18.5)
    sag = _level(_fade(_sag(female("pitch_sag", "long_tones/straight/f1_long_straight_a", 4.35, 6.95))), -18.5)
    phrase_02 = puts_phrases("phrase_02", ee, oo, nasal, ah, sag)
    return [take_01, take_02, take_03, take_04, take_05, take_06, phrase_01, phrase_02]


def _frames(track: dsp.VoiceTrack, start: int, end: int) -> np.ndarray:
    indices = np.arange(math.ceil(start / PITCH_FRAME_SAMPLES), math.ceil(end / PITCH_FRAME_SAMPLES))
    return indices[indices < track.n]


def _note(hz: float) -> str:
    return note_name_from_midi(69 + 12 * math.log2(hz / 440))


def _boundary(clip: Clip, track: dsp.VoiceTrack, dip_id: str) -> dict:
    def pitch(a: int, b: int) -> tuple[float, str]:
        f0 = track.f0[_frames(track, a, b)]
        hz = float(np.median(f0[f0 > 0]))
        return hz, _note(hz)

    start, end = (clip.placements[dip_id][key] for key in ("start_sample", "end_sample"))
    center = (start + end) // 2
    pre_hz, pre_note = pitch(start - round(0.17 * RATE), start - round(0.02 * RATE))
    post_hz, post_note = pitch(end + round(0.02 * RATE), end + round(0.17 * RATE))
    return {**_range(start, end), "center_sample": center, "center_sec": center / RATE,
            "pre_f0_hz": pre_hz, "pre_note": pre_note, "post_f0_hz": post_hz, "post_note": post_note}


def _active_bounds(audio: np.ndarray, placement: dict, trim_head: int = 0) -> tuple[int, int]:
    start = placement["start_sample"] + trim_head
    stop = placement["end_sample"]
    active_starts, active_ends, _ = _activity(audio[start:stop])
    return start + int(active_starts[0]), start + int(active_ends[-1])


def _annotations(
    clips: dict[str, Clip], tracks: dict[str, dsp.VoiceTrack], audio: dict[str, np.ndarray],
) -> tuple[list[dict], list[dict], dict]:
    p1, p2 = (clips[track_id] for track_id in TRACK_IDS)
    flip = _boundary(p1, tracks[p1.clip_id], "phrase_01_crack_dip")
    center = flip["center_sample"]
    collapse = p1.placements["collapse"]
    fry = p1.placements["strain_fry"]
    sag = p2.placements["pitch_sag"]

    def event(event_id, track, span, kind, severity, difficulty, evidence, note="") -> dict:
        start, end = span
        return {
            "track_id": track, "start_sec": start / RATE, "end_sec": end / RATE, "event_type": kind,
            "pitch_note": note, "severity": severity, "evidence": evidence, "difficulty": difficulty, "event_id": event_id,
        }

    events = [
        event("e01", p1.clip_id, (center - round(0.15 * RATE), center + round(0.25 * RATE)), "换声断层", 5, "L1",
              "强音芯在短促的下陷处突然脱接，音高与共鸣位置同时跳变。", flip["pre_note"]),
        event("e02", p1.clip_id, _active_bounds(audio[p1.clip_id], collapse, collapse["crossfade_samples"]),
              "气息塌陷漏气", 4, "L2", "断点后气流持续盖过元音，后续音符都缺少前半句的音芯。"),
        event("e03", p1.clip_id, (fry["start_sample"], fry["end_sample"]), "声带挤卡", 5, "L1",
              "平顺长音之间出现颗粒粗重的脉冲段，音芯反复卡滞，随后恢复较均匀的长音。"),
        event("e04", p2.clip_id, _active_bounds(audio[p2.clip_id], p2.placements["nasal"]), "鼻音泄漏", 4, "L2",
              "跨几个音仍有同一层闷嗡，元音内部有明显的空洞感。"),
        event("e05", p2.clip_id, (sag["start_sample"] + round(0.60 * RATE), sag["end_sample"] - round(0.10 * RATE)),
              "音准失稳", 4, "L2", "元音维持期间音高中心向下走，末段在较低位置停留。"),
    ]
    decoys = []
    for clip, name, decoy in ((p1, "vibrato", "normal_vibrato"), (p1, "pianissimo", "soft_pianissimo"),
                              (p2, "vowel_i", "oral_forward"), (p2, "belt_a", "oral_forward")):
        placement = clip.placements[name]
        start, end = (placement[key] for key in ("start_sample", "end_sample"))
        body_end = end if clip is p2 else end - round(0.70 * RATE)
        decoys.append({"track_id": clip.clip_id, "start_sec": start / RATE, "end_sec": body_end / RATE, "decoy_type": decoy})
        if body_end < end:
            decoys.append({"track_id": clip.clip_id, "start_sec": body_end / RATE, "end_sec": end / RATE, "decoy_type": "release_decay"})
    return events, decoys, flip


def _high_notes(clip: Clip, track: dsp.VoiceTrack) -> tuple[list[dict], list[dict], list[dict]]:
    public, truth, readings = [], [], []
    definitions = (
        ("vowel_i", "EE", "EH", "窄而明亮的 /i/ 音色贯穿上行和高点。LPC 多数帧落到 EH。"),
        ("vowel_u", "OO", "OH", "圆唇 /u/ 的集中暗色延续到高点。LPC 多数帧落到 OH。"),
        ("belt_a", "AH", "AH", "开口 /ɑ/ 的前聚焦在高点仍清晰。LPC 多数帧同样给出 AH。"),
    )
    for window_id, (clip_id, vowel, expected, note) in zip(WINDOW_IDS, definitions):
        part = clip.placements[clip_id]
        frames = _frames(track, part["start_sample"], part["end_sample"])
        high = track.f0[frames] >= 480
        runs = np.flatnonzero(np.diff(high, prepend=False, append=False)).reshape(-1, 2)
        if not len(runs):
            raise ValueError(f"No ≥480 Hz note in {clip_id}")
        a, b = max(runs, key=lambda interval: interval[1] - interval[0])
        frames = frames[a:b]
        low, middle, top = np.percentile(track.f0[frames], (0, 50, 100))
        votes = Counter(track.vowelNames[v] for v in track.vowel[frames] if v < len(track.vowelNames))
        lpc = votes.most_common(1)[0][0] if votes else ""
        if lpc != expected or _note(middle) != "C5":
            raise ValueError(f"{window_id} expected {expected} on a C5 note, got {lpc} at {middle:.2f} Hz")
        span = _range(int(frames[0]) * PITCH_FRAME_SAMPLES, (int(frames[-1]) + 1) * PITCH_FRAME_SAMPLES)
        ids = {"window_id": window_id, "track_id": clip.clip_id}
        public.append({**ids, "start_sec": span["start_sec"], "end_sec": span["end_sec"]})
        truth.append({**ids, "perceived_vowel": vowel, "lpc_trap_note": note})
        readings.append({
            **ids, **span, "perceived_vowel": vowel, "lpc_vowel": lpc, "lpc_votes": dict(votes),
            "min_f0_hz": float(low), "median_f0_hz": float(middle), "max_f0_hz": float(top),
            "lpc_formants_median_hz": np.median(track.formants[frames[track.sung[frames]]], axis=0).tolist(),
        })
    return public, truth, readings


def _sag_readings(clip: Clip, track: dsp.VoiceTrack) -> dict:
    start = clip.placements["pitch_sag"]["start_sample"]
    end = clip.placements["pitch_sag"]["end_sample"]
    f0 = track.f0[_frames(track, start, end)]
    trend = _pitch_trend(f0)
    early, held = np.median(trend[15:55]), np.median(trend[220:255])
    change = float(1200 * (held - early))
    measurements = []
    for sec in (0.35, 0.55, 0.85, 1.15, 1.45, 1.75, 2.05, 2.35):
        position = round(sec * RATE / PITCH_FRAME_SAMPLES)
        measurements.append({"local_sec": sec, "f0_center_hz": float(np.exp2(trend[position])),
                             "from_initial_cents": float(1200 * (trend[position] - early))})
    return {"initial_f0_hz": float(np.exp2(early)), "held_f0_hz": float(np.exp2(held)), "change_cents": change,
            "trend_gaussian_sigma_sec": 0.12, "initial_span_sec": [0.15, 0.55], "held_span_sec": [2.20, 2.55],
            "trajectory": measurements}


def _measure(track: dsp.VoiceTrack, *, part_a: bool) -> dict:
    summary = dsp.summarize_track(track)
    if summary is None:
        raise ValueError("No sung response in assembled audio")
    model = dsp.SCALES["breath"]
    logits = np.full(track.n, model["intercept"])
    for name, center, scale, weight in zip(model["features"], model["mean"], model["scale"], model["coef"]):
        logits += weight * (getattr(track, name).astype(np.float64) - center) / scale
    raw_breath = expit(logits)
    summary["raw_breath_median"] = float(np.median(raw_breath[track.sung]))
    summary["first_sung_sec"] = float(np.flatnonzero(track.sung)[0] * track.hop)
    summary["median_nhr_low_db"] = float(np.median(track.nhrLow[track.sung]))
    summary["median_nhr_high_db"] = float(np.median(track.nhrHigh[track.sung]))
    summary["median_h1_h2_db"] = float(np.median(track.h1h2[track.sung]))
    if part_a:
        low, high = MALE_MODAL_PITCH_HZ
        in_range = track.sung & (track.f0 >= low) & (track.f0 <= high)
        summary["raw_breath_modal_pitch_median"] = float(np.median(raw_breath[in_range]))
        summary["raw_breath_modal_pitch_frames"] = int(np.count_nonzero(in_range))
    return summary


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8", newline="\n")


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _generate(source: Path, stage: Path) -> dict:
    input_dir, private = stage / "input", stage / "private"
    input_dir.mkdir()
    private.mkdir()
    clips = {clip.clip_id: clip for clip in _assemble(source)}
    tracks, audio, files = {}, {}, {}
    for clip_id, clip in clips.items():
        path = input_dir / f"{clip_id}.wav"
        write_wav_24bit_48k(path, clip.samples)
        samples, fs = read_mono(path)
        gender = "female" if clip_id == "phrase_02" else "male"
        track = dsp.analyze_audio(samples, fs, gender)
        tracks[clip_id], audio[clip_id] = track, samples
        if samples[0] != 0 or samples[-1] != 0:
            raise ValueError(f"Nonzero edge samples in {path.name}")
        for placement in clip.placements.values():
            if any(op["op"] == "digital_silence" for op in placement["operations"]):
                if samples[placement["start_sample"]:placement["end_sample"]].any():
                    raise ValueError(f"Nonzero gap samples in {path.name}")
        files[clip_id] = {
            "filename": f"input/{path.name}", "singer": f"{gender}1", "sha256": sha256(path.read_bytes()).hexdigest(),
            **_range(0, len(samples)), "peak_dbfs": _peak(samples), "active_rms_dbfs": _active_rms(samples),
            "mean_sample": float(np.mean(samples)), "finite_samples": bool(np.isfinite(samples).all()),
            "max_abs_adjacent_step": float(np.max(np.abs(np.diff(samples)))),
            "first_last_sample": [float(samples[0]), float(samples[-1])],
            "operations": clip.operations, "ledger": list(clip.placements.values()),
            "chimera_dsp": _measure(track, part_a=clip_id in TAKE_IDS),
        }
    audio_check = check_task_audio(stage)
    expected = {f"{clip_id}.wav" for clip_id in TAKE_IDS + TRACK_IDS}
    if (not audio_check["ok"] or {item["filename"] for item in audio_check["files"]} != expected
            or audio_check["total_duration_sec"] > 150 or max(row["peak_dbfs"] for row in files.values()) >= -1.0):
        raise ValueError(f"Rendered WAVs failed the U2 audio limits: {audio_check}")

    dsp_takes = {take_id: files[take_id]["chimera_dsp"] for take_id in TAKE_IDS}
    drive = sorted(TAKE_IDS, key=lambda take_id: dsp_takes[take_id]["press"], reverse=True)
    if tuple(drive) != DRIVE_ORDER:
        raise ValueError(f"Measured Press order disagrees with the locked drive order: {drive}")
    breath = sorted(TAKE_IDS, key=lambda take_id: dsp_takes[take_id]["raw_breath_modal_pitch_median"], reverse=True)
    if tuple(breath) != BREATHINESS_ORDER:
        raise ValueError(f"Raw breath order within the singer's modal pitch band: {breath}")
    if dsp_takes["take_01"]["maxGritStreak"] < 0.18:
        raise ValueError("take_01 did not reproduce the Chimera Grit false positive")
    nasal = dsp_takes["take_02"]
    if nasal["press"] < 0.60 or nasal["ring"] < 0.60 or nasal["maxGritStreak"] >= 0.18:
        raise ValueError("take_02 did not reproduce the nasal-coupling blind spot")

    events, decoys, flip = _annotations(clips, tracks, audio)
    windows, vowels, vowel_readings = _high_notes(clips["phrase_02"], tracks["phrase_02"])
    sag = _sag_readings(clips["phrase_02"], tracks["phrase_02"])
    if not -95 <= sag["change_cents"] <= -80:
        raise ValueError(f"Expected a sustained 80–95 cent measured pitch sag, got {sag['change_cents']:+.2f} cents")

    take_05 = clips["take_05"]
    take_05_track = tracks["take_05"]
    take_05_flip = _boundary(take_05, take_05_track, "take_05_crack_dip")
    belt_f0 = take_05_track.f0[_frames(take_05_track, take_05.placements["belt"]["start_sample"], take_05_flip["start_sample"])]
    belt_max = float(np.max(belt_f0))
    take_05_flip.update(belt_first_voiced_hz=float(belt_f0[belt_f0 > 0][0]), belt_max_f0_hz=belt_max, belt_max_note=_note(belt_max))

    _write_json(input_dir / "high_note_windows.json", {"windows": windows})
    _write_json(input_dir / "answer_contract.json", answer_contract())
    (input_dir / "prompt.md").write_text(prompt(windows), encoding="utf-8")
    _write_json(private / "part_a_gt.json", part_a_truth())
    _write_csv(private / "part_b_events_gt.csv", EVENT_FIELDS, events)
    _write_csv(private / "part_b_optional_events.csv", EVENT_FIELDS, [])
    _write_csv(private / "part_b_decoys.csv", DECOY_FIELDS, decoys)
    _write_json(private / "part_b_vowels_gt.json", {"high_note_vowels": vowels})
    anchors_path = private / "part_c_anchors.json"
    _write_json(anchors_path, part_c_anchors())
    _write_json(private / "rubric.json", build_u2_rubric_skeleton(TASK_ID, load_part_c_anchors(anchors_path)))
    submission = build_gt_submission(stage)
    _write_json(private / "gt_submission.json", submission)
    (private / "gt_report.md").write_text(gt_report(submission, windows, flip, sag), encoding="utf-8")
    _write_json(private / "curation_manifest.json", {
        "schema_version": LEGACY_SCHEMA_VERSION, "task_id": TASK_ID,
        "dataset": "VocalSet", "dataset_doi": "10.5281/zenodo.1442513", "license": "CC BY 4.0",
        "sample_rate": RATE, "time_convention": "half-open sample spans at 48000 Hz, unless identified as source times",
        "active_rms_method": "20 ms blocks with power above the 95th percentile minus 30 dB, sample-weighted",
        "audio_check": audio_check, "files": files, "measured_drive_order": drive,
        "acoustic_breathiness_order": BREATHINESS_ORDER,
        "raw_breath_proxy_order": sorted(TAKE_IDS, key=lambda take_id: dsp_takes[take_id]["raw_breath_median"], reverse=True),
        "modal_pitch_raw_breath_order": breath, "modal_pitch_band_hz": MALE_MODAL_PITCH_HZ,
        "breathiness_audit": "The full-track raw NHR-based proxy rises on fry pulses with subharmonic and octave tracking. The median within the singer's broad modal pitch band agrees with the acoustic ordering and leads for take_01.",
        "take_05_flip": take_05_flip,
        "e01_flip": flip, "e05_sag": sag, "high_notes": vowel_readings,
        "optional_events": "None curated. The decoy spans remain eligible for false-positive deductions.",
    })
    (stage / "LICENSE_AND_CREDITS.md").write_text(CREDITS, encoding="utf-8")
    return {"status": "OK", "task_id": TASK_ID, "total_duration_sec": audio_check["total_duration_sec"],
            "files": audio_check["files"], "high_note_windows": windows}


def _render_v22_clip(source: Path, clip: v22.FrozenSource, edge: NDArray[np.float64]) -> tuple[bytes, dict]:
    path = source / clip.path
    if not path.resolve().is_relative_to(source):
        raise ValueError(f"{clip.path}: source is outside the VocalSet root")
    native = path.read_bytes()
    if sha256(native).hexdigest() != clip.source_sha256:
        raise ValueError(f"{clip.path}: source SHA-256 differs from the frozen manifest")
    with sf.SoundFile(io.BytesIO(native)) as wav:
        if (wav.format, wav.samplerate, wav.channels, wav.subtype, wav.frames) != (
            "WAV", v22.SOURCE_RATE, 1, "PCM_16", clip.source_frames,
        ):
            raise ValueError(f"{clip.path}: source format or frame count differs from the frozen manifest")
        v22.validate_source_span(clip.path, clip.start, clip.stop, wav.frames)
        wav.seek(clip.start)
        samples = wav.read(v22.SOURCE_SAMPLES, dtype="float64")
    if len(samples) != v22.SOURCE_SAMPLES:
        raise ValueError(f"{clip.path}: incomplete source slice")
    output = resample_poly(samples, 160, 147, window=("kaiser", 5.0), padtype="constant")
    if len(output) != v22.OUTPUT_SAMPLES:
        raise ValueError(f"{clip.path}: incorrect resampled frame count")
    output[:v22.FADE_SAMPLES] *= edge
    output[-v22.FADE_SAMPLES:] *= edge[::-1]
    rms_before = active_rms_v22(output)
    gain = v22.TARGET_RMS - rms_before
    if abs(gain) > v22.MAX_GAIN:
        raise ValueError(f"{clip.path}: required gain {gain:.4f} dB exceeds the frozen range")
    scaled = output * 10 ** (gain / 20)
    if sample_peak_dbfs(scaled) > v22.PEAK_LIMIT:
        raise ValueError(f"{clip.path}: insufficient peak margin after the scalar gain")
    encoded, decoded = encode_v22_pcm(scaled)
    rms, peak = measure_v22_audio(decoded)
    digest = sha256(encoded).hexdigest()
    if digest != clip.wav_sha256 or round(rms, 8) != clip.rms or round(peak, 4) != clip.peak:
        raise ValueError(f"{clip.id}: re-decoded PCM differs from the frozen measurement")
    origin = Path(clip.path)
    row = {
        "group": clip.group, "path": f"FULL/{clip.path}", "start": clip.start, "stop": clip.stop,
        "source_frames": clip.source_frames, "source_sha256": clip.source_sha256,
        "singer": origin.parts[0], "source_instruction": origin.parent.name,
        "n48": len(decoded), "gain": gain, "rms_before_gain": rms_before,
        "rms": rms, "peak": peak, "wav_sha256": digest,
    }
    return encoded, row


def _generate_v22(source: Path, stage: Path, seed: int) -> dict:
    from .baselines import run_v22_baselines

    input_dir, private = stage / "input", stage / "private"
    input_dir.mkdir()
    private.mkdir()
    track_ids = v22.form_tracks(seed)
    order_ids, displayed_roles = v22.order_ids(seed)
    edge = (1 - np.cos(np.linspace(0, np.pi, v22.FADE_SAMPLES))) / 2
    rows = []
    for clip in v22.SOURCES:
        identifier = track_ids[clip.id]
        encoded, row = _render_v22_clip(source, clip, edge)
        (input_dir / f"{identifier}.wav").write_bytes(encoded)
        rows.append({"id": identifier, **row})

    orders = v22_orders(seed, track_ids)
    _write_json(input_dir / "orders.json", orders)
    _write_json(input_dir / "answer_contract.json", v22_answer_contract())
    (input_dir / "prompt.md").write_text(v22_prompt(orders), encoding="utf-8", newline="\n")
    anchors = v22_reference_atoms(order_ids, track_ids)
    manifest = {
        "schema_version": v22.SCHEMA_VERSION, "task_id": v22.TASK_ID, "form_seed": seed,
        "track_ids": track_ids, "order_ids": order_ids, "clips": rows,
        "manifest_sha256": v22.manifest_digest(rows), "frozen_manifest_sha256": v22.FROZEN_MANIFEST_SHA256,
        "dataset": "VocalSet 1.1", "dataset_doi": v22.DATASET_DOI, "license": "CC BY 4.0",
        "vocalset_root": source.relative_to(WORKSPACE).as_posix(),
        "singers": len({row["singer"] for row in rows}),
        "units": {"source": "44100 Hz source samples", "output": "48000 Hz delivered samples", "interval": "[start, stop)"},
        "operations": {
            "slice_samples": v22.SOURCE_SAMPLES,
            "resample_poly": {"up": 160, "down": 147, "window": ["kaiser", 5.0], "padtype": "constant"},
            "cosine_fade_samples_per_edge": v22.FADE_SAMPLES,
            "gain": {"target_active_rms_dbfs": v22.TARGET_RMS, "limit_db": v22.MAX_GAIN,
                     "block_ms": 20, "percentile": 95, "strict_threshold_factor": 0.001},
            "format": "WAV", "subtype": "PCM_24", "channels": 1,
        },
        "output_evidence_windows": {key: atom["window_s"] for key, atom in anchors.items() if atom["route"] == "TEXT"},
    }
    _write_json(private / "curation_manifest.json", manifest)
    _write_json(private / "perceptual_anchors.json", {
        "schema_version": v22.SCHEMA_VERSION, "gold_version": v22.GOLD_VERSION,
        "independent_listening": "pending", "anchors": {key: item for key, item in anchors.items() if item["route"] == "TEXT"},
    })
    gold = v22.remap_submission(v22.reference(), track_ids, order_ids)
    gold = {order_ids[role]: gold[order_ids[role]] for role in displayed_roles}
    _write_json(private / "gt_submission.json", gold)
    rubric = build_v22_rubric(manifest, v22_artifact_hashes(stage))
    _write_json(private / "rubric.json", rubric)
    (private / "gt_report.md").write_text(v22_gt_report(gold, rubric), encoding="utf-8", newline="\n")
    (stage / "LICENSE_AND_CREDITS.md").write_text(V22_CREDITS, encoding="utf-8", newline="\n")
    (stage / "TASK.md").write_text("# U2 v2.2\n\n[Open the task prompt](input/prompt.md).\n", encoding="utf-8", newline="\n")
    audio = check_task_audio(stage)
    if not audio["ok"]:
        raise ValueError(f"Staged v2.2 WAVs failed validation: {audio['errors']}")
    run_v22_baselines(stage, None, private / "baseline_report.md")
    return {**audio, "task_id": v22.TASK_ID, "form_seed": seed}


def build_u2_task(
    task_dir: str | Path = DEFAULT_TASK_DIR, *, vocalset_dir: str | Path = DEFAULT_VOCALSET_DIR,
    schema_version: str = v22.SCHEMA_VERSION, form_seed: int = v22.DEFAULT_FORM_SEED,
) -> dict:
    """Build and validate all task artifacts offline, publishing only within this workspace."""
    requested = Path(task_dir).absolute()
    task, source = requested.resolve(), Path(vocalset_dir).resolve()
    if requested.is_symlink():
        raise ValueError("The task directory may not be a symlink")
    if any(path == WORKSPACE or not path.is_relative_to(WORKSPACE) for path in (task, source)):
        raise ValueError("The task and VocalSet staging directories must be inside the workspace")
    if task.is_relative_to(source) or source.is_relative_to(task):
        raise ValueError("The task and VocalSet staging directories must be disjoint")
    if not source.is_dir():
        raise ValueError(f"Local VocalSet staging directory does not exist: {source}")
    if schema_version not in (LEGACY_SCHEMA_VERSION, v22.SCHEMA_VERSION):
        raise ValueError(f"Unsupported U2 schema version {schema_version!r}")
    task.parent.mkdir(parents=True, exist_ok=True)
    lock = task.parent / f".{task.name}.build-lock"
    lock.mkdir()
    try:
        if task.exists():
            allowed = {"input", "private", "LICENSE_AND_CREDITS.md", "TASK.md"}
            if not task.is_dir() or any(path.name not in allowed or path.resolve() != path for path in task.iterdir()):
                raise ValueError("The target must be empty or contain a U2 task directory")
        temporary = Path(mkdtemp(dir=task.parent, prefix=f".{task.name}-"))
        stage, previous = temporary / "task", temporary / "previous"
        published = False
        try:
            stage.mkdir()
            result = _generate_v22(source, stage, form_seed) if schema_version == v22.SCHEMA_VERSION else _generate(source, stage)
            if task.exists():
                task.replace(previous)
            try:
                stage.replace(task)
            except BaseException:
                if previous.exists():
                    previous.replace(task)
                raise
            published = True
        finally:
            if (published or not previous.exists()) and temporary.resolve().is_relative_to(WORKSPACE):
                shutil.rmtree(temporary)
    finally:
        lock.rmdir()
    return {**result, "task_dir": task.relative_to(WORKSPACE).as_posix()}
