"""Audio checks and sample-accurate editing for U2 task preparation."""

from __future__ import annotations

import hashlib
import io
import math
import struct
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.typing import ArrayLike, NDArray
from scipy.signal import resample_poly, sosfilt

from . import v22_spec as v22
from .schemas import TAKE_IDS, TRACK_IDS, load_v22_manifest, load_v22_orders, task_schema_version, v22_asset

WAV_SAMPLE_RATE = 48000
_PCM24_LIMIT = 1.0 - 2.0**-23


def _mono_samples(samples: ArrayLike) -> NDArray[np.float64]:
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected a one-dimensional array of finite mono samples")
    return x


def read_mono(path: str | Path) -> tuple[NDArray[np.float64], int]:
    """Read a sound file and average its channels to mono."""
    audio, fs = sf.read(path, dtype="float64", always_2d=True)
    return _mono_samples(audio.mean(axis=1)), fs


def write_wav_24bit_48k(path: str | Path, samples: ArrayLike, fs: int = WAV_SAMPLE_RATE) -> None:
    """Write mono PCM_24 WAV, resampling with a low-pass filter if needed."""
    x = _mono_samples(samples)
    if fs <= 0:
        raise ValueError("Sample rate must be positive")
    if np.max(np.abs(x), initial=0.0) >= 1.0:
        raise ValueError("Input samples must be below full scale")
    if x.size and fs != WAV_SAMPLE_RATE:
        divisor = math.gcd(fs, WAV_SAMPLE_RATE)
        x = resample_poly(x, WAV_SAMPLE_RATE // divisor, fs // divisor)
    peak = np.max(np.abs(x), initial=0.0)
    if peak > _PCM24_LIMIT:
        x = x * (_PCM24_LIMIT / peak)
    sf.write(path, x, WAV_SAMPLE_RATE, format="WAV", subtype="PCM_24")


def check_task_audio(task_dir: str | Path) -> dict:
    """Inspect the WAVs in a task directory's input/ folder or an input directory."""
    root = Path(task_dir)
    task = root.parent if root.name == "input" and (root / "orders.json").is_file() else root
    try:
        version = task_schema_version(task)
    except (OSError, ValueError) as exc:
        return {"status": "FAIL", "ok": False, "total_duration_sec": 0, "files": [], "errors": [str(exc)]}
    if version == v22.SCHEMA_VERSION:
        return _check_v22_audio(task)
    input_dir = root / "input" if (root / "input").is_dir() else root
    paths = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav") if input_dir.is_dir() else []
    neutral_names = {f"{identifier}.wav" for identifier in TAKE_IDS + TRACK_IDS}
    errors: list[str] = []
    files = []
    durations = []
    if not paths:
        errors.append(f"No WAV files in {input_dir}")
    for path in paths:
        if path.name not in neutral_names:
            errors.append(f"{path.name}: expected a neutral U2 filename")
        try:
            with sf.SoundFile(path) as wav:
                duration = len(wav) / wav.samplerate
                durations.append(duration)
                if wav.format not in {"WAV", "WAVEX"} or wav.subtype != "PCM_24":
                    errors.append(f"{path.name}: expected PCM_24 WAV, got {wav.format}/{wav.subtype}")
                if wav.samplerate != WAV_SAMPLE_RATE:
                    errors.append(f"{path.name}: expected 48000 Hz, got {wav.samplerate}")
                if wav.channels != 1:
                    errors.append(f"{path.name}: expected mono, got {wav.channels} channels")
                peak = 0.0
                for block in wav.blocks(blocksize=WAV_SAMPLE_RATE, dtype="float64"):
                    peak = max(peak, float(np.max(np.abs(block), initial=0.0))) if np.isfinite(block).all() else math.inf
                if peak >= 1.0:
                    errors.append(f"{path.name}: peak must be finite and below 0 dBFS")
                files.append({
                    "filename": path.name, "sample_rate": wav.samplerate, "subtype": wav.subtype,
                    "channels": wav.channels, "duration_sec": duration,
                    "peak_dbfs": 20.0 * math.log10(peak) if 0.0 < peak < math.inf else None,
                })
        except (OSError, RuntimeError, ValueError) as exc:
            errors.append(f"{path.name}: {exc}")
    total_duration = math.fsum(durations)
    if total_duration > 180.0:
        errors.append(f"Total duration {total_duration:.3f}s exceeds 180s")
    return {
        "status": "FAIL" if errors else "OK",
        "ok": not errors, "total_duration_sec": total_duration, "files": files, "errors": errors,
    }


def active_rms_v22(samples: NDArray[np.float64]) -> float:
    """Measure sample-weighted power above the frozen 20 ms activity threshold."""
    blocks = samples.reshape(-1, v22.RATE // 50)
    powers = np.mean(blocks ** 2, axis=1)
    active = powers[powers > np.percentile(powers, 95) * 0.001]
    if not active.size:
        raise ValueError("No active RMS blocks")
    return float(10 * np.log10(np.maximum(active.mean(), 1e-20)))


def sample_peak_dbfs(samples: NDArray[np.float64]) -> float:
    return float(10 * np.log10(np.maximum(np.max(samples ** 2), 1e-20)))


def decode_v22_pcm(encoded: bytes) -> NDArray[np.float64]:
    """Decode the neutral PCM container and reject any auxiliary WAV chunks."""
    if len(encoded) < 12 or encoded[:4] != b"RIFF" or encoded[8:12] != b"WAVE":
        raise ValueError("Expected a RIFF WAV container")
    if struct.unpack_from("<I", encoded, 4)[0] != len(encoded) - 8:
        raise ValueError("Invalid WAV container size")
    chunks = []
    offset = 12
    while offset + 8 <= len(encoded):
        chunk, size = struct.unpack_from("<4sI", encoded, offset)
        chunks.append(chunk)
        offset += 8 + size + (size % 2)
    if chunks != [b"fmt ", b"data"] or offset != len(encoded):
        raise ValueError("Expected a WAV containing only fmt and data chunks")
    with sf.SoundFile(io.BytesIO(encoded)) as wav:
        if (wav.format, wav.subtype, wav.channels, wav.samplerate, wav.frames) != (
            "WAV", "PCM_24", 1, v22.RATE, v22.OUTPUT_SAMPLES,
        ):
            raise ValueError("Expected 144000 samples of mono 48 kHz PCM_24 WAV")
        return _mono_samples(wav.read(dtype="float64"))


def encode_v22_pcm(samples: NDArray[np.float64]) -> tuple[bytes, NDArray[np.float64]]:
    """Write one already-resampled form clip with no library-added gain."""
    samples = _mono_samples(samples)
    if len(samples) != v22.OUTPUT_SAMPLES or np.max(abs(samples)) >= 1:
        raise ValueError("Invalid sample count or PCM overflow")
    target = io.BytesIO()
    sf.write(target, samples, v22.RATE, format="WAV", subtype="PCM_24")
    encoded = target.getvalue()
    return encoded, decode_v22_pcm(encoded)


def measure_v22_audio(samples: NDArray[np.float64]) -> tuple[float, float]:
    rms, peak = active_rms_v22(samples), sample_peak_dbfs(samples)
    if abs(rms - v22.TARGET_RMS) > v22.RMS_TOLERANCE:
        raise ValueError(f"Active RMS {rms:.8f} dBFS differs from {v22.TARGET_RMS:.1f} dBFS")
    if peak > v22.PEAK_LIMIT:
        raise ValueError(f"Sample peak {peak:.4f} dBFS exceeds {v22.PEAK_LIMIT:.1f} dBFS")
    return rms, peak


def _check_v22_audio(root: Path) -> dict:
    result = {
        "schema_version": v22.SCHEMA_VERSION, "status": "FAIL", "ok": False,
        "files": [], "errors": [], "group_counts": {}, "total_duration_sec": 0,
    }
    files, errors = result["files"], result["errors"]
    try:
        manifest = load_v22_manifest(root)
        load_v22_orders(root, manifest)
        allowed = {f"{clip['id']}.wav" for clip in manifest["clips"]} | {"orders.json", "answer_contract.json", "prompt.md"}
        found = {path.name for path in (root / "input").iterdir()}
        if found != allowed:
            errors.append(f"Unexpected public files {sorted(found - allowed)}; missing {sorted(allowed - found)}")
        for filename in ("answer_contract.json", "prompt.md"):
            v22_asset(root, f"input/{filename}")
    except (OSError, RuntimeError, ValueError) as exc:
        errors.append(str(exc))
        return result

    for clip in sorted(manifest["clips"], key=lambda item: item["id"]):
        filename = f"{clip['id']}.wav"
        try:
            encoded = v22_asset(root, f"input/{filename}").read_bytes()
            samples = decode_v22_pcm(encoded)
            rms, peak = measure_v22_audio(samples)
            digest = hashlib.sha256(encoded).hexdigest()
            if digest != clip["wav_sha256"]:
                raise ValueError("WAV SHA-256 differs from the manifest")
            if samples[0] != 0 or samples[-1] != 0:
                raise ValueError("Expected zero endpoints after the edge fades")
            files.append({
                "filename": filename, "group": clip["group"], "sample_rate": v22.RATE,
                "frames": len(samples), "duration_sec": len(samples) / v22.RATE, "channels": 1,
                "subtype": "PCM_24", "active_rms_dbfs": rms, "peak_dbfs": peak, "wav_sha256": digest,
            })
        except (OSError, RuntimeError, ValueError) as exc:
            errors.append(f"{filename}: {exc}")
    group_counts = {group: sum(row["group"] == group for row in files) for group in v22.GROUP_COUNTS}
    if group_counts != v22.GROUP_COUNTS:
        errors.append(f"Expected group counts {v22.GROUP_COUNTS}, got {group_counts}")
    result.update(
        ok=not errors, status="FAIL" if errors else "OK", group_counts=group_counts,
        total_duration_sec=sum(row["duration_sec"] for row in files),
        manifest_sha256=manifest["manifest_sha256"],
    )
    return result


def _peak_section(freq: float, q: float, db: float, fs: int) -> list[float]:
    angle = 2.0 * math.pi * freq / fs
    gain = 10.0 ** (db / 40.0)
    alpha = math.sin(angle) / (2.0 * q)
    middle = -2.0 * math.cos(angle)
    a0 = 1.0 + alpha / gain
    return [(1.0 + alpha * gain) / a0, middle / a0, (1.0 - alpha * gain) / a0,
            1.0, middle / a0, (1.0 - alpha / gain) / a0]


def _high_shelf(freq: float, db: float, fs: int) -> list[float]:
    angle = 2.0 * math.pi * freq / fs
    gain = 10.0 ** (db / 40.0)
    c = math.cos(angle)
    # RBJ shelf with slope 1, the broadest transition without resonance.
    beta = math.sqrt(2.0 * gain) * math.sin(angle)
    plus, minus = gain + 1.0, gain - 1.0
    a0 = plus - minus * c + beta
    return [
        gain * (plus + minus * c + beta) / a0, -2.0 * gain * (minus + plus * c) / a0,
        gain * (plus + minus * c - beta) / a0, 1.0,
        2.0 * (minus - plus * c) / a0, (plus - minus * c - beta) / a0,
    ]


def apply_nasal_coupling(x: ArrayLike, fs: int, strength: float = 1.0) -> NDArray[np.float64]:
    """Apply fixed nasal pole/zero pairs with RMS matching where peak headroom allows."""
    samples = _mono_samples(x)
    if fs <= 7600:
        raise ValueError("Sample rate must put the 3.8 kHz shelf below Nyquist")
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("strength must be finite and nonnegative")
    if not samples.size or strength == 0 or not samples.any():
        return samples.copy()
    sos = [
        _peak_section(270.0, 3.0, 5.0 * strength, fs),      # First nasal pole.
        _peak_section(950.0, 4.5, -14.0 * strength, fs),    # Oral-nasal antiresonance.
        _peak_section(550.0, 0.8, -3.0 * strength, fs),     # Broad F1 damping.
        _peak_section(1250.0, 3.2, 4.0 * strength, fs),     # Second nasal pole.
        _high_shelf(3800.0, -3.5 * strength, fs),
    ]
    filtered = sosfilt(sos, samples)
    scale = math.sqrt(float(np.mean(samples**2)) / float(np.mean(filtered**2)))
    scale = min(scale, _PCM24_LIMIT / np.max(np.abs(filtered)))
    return filtered * scale


def sequence_clips(
    clips: Iterable[ArrayLike | tuple[str, ArrayLike]], fs: int, crossfade_ms: float = 25.0,
) -> tuple[NDArray[np.float64], list[dict]]:
    """Join mono clips with a complementary cosine crossfade and an exclusive-end ledger."""
    if fs <= 0 or not math.isfinite(crossfade_ms) or crossfade_ms < 0:
        raise ValueError("Sample rate and crossfade must be valid")
    fade_target = math.floor(crossfade_ms * fs / 1000.0 + 0.5)
    ledger = []
    arrays = []
    end = available_tail = 0
    for i, clip in enumerate(clips, 1):
        clip_id, raw = clip if isinstance(clip, tuple) and len(clip) == 2 and isinstance(clip[0], str) else (f"clip_{i:02d}", clip)
        samples = _mono_samples(raw)
        fade = min(fade_target, available_tail, samples.size)
        start = end - fade
        end = start + samples.size
        available_tail = samples.size - fade
        arrays.append(samples)
        ledger.append({
            "clip_id": clip_id, "start_sample": start, "end_sample": end,
            "start_sec": start / fs, "end_sec": end / fs, "crossfade_samples": fade,
        })
    audio = np.empty(end, dtype=np.float64)
    for samples, placement in zip(arrays, ledger):
        start, end, fade = (placement[key] for key in ("start_sample", "end_sample", "crossfade_samples"))
        if fade:
            ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(fade) + 0.5) / fade)
            audio[start:start + fade] = audio[start:start + fade] * (1.0 - ramp) + samples[:fade] * ramp
        audio[start + fade:end] = samples[fade:]
    return audio, ledger
