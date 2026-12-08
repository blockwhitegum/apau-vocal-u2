"""Rev 10 mastering, source provenance, and delivered WAV checks."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.signal import firwin, lfilter, resample_poly, welch
from scipy.stats import rankdata

from .schemas import EVENT_TRACK, EVENT_TRACK_SECONDS, WINDOW_TRACK, WINDOW_TRACK_SECONDS

if TYPE_CHECKING:
    from .u2_spec import Clip

SAMPLE_RATE = 48000


SUBTYPE = "PCM_24"


MIX_SECONDS = 3.80


MIX_RMS_DBFS = -18.0


PEAK_DBFS = -1.50


PCM_STEP = 2 ** -23


_LPF_TAPS = firwin(513, 20000.0, fs=SAMPLE_RATE, window=("kaiser", 8.0))


def frames(sec: float) -> int:
    return round(sec * SAMPLE_RATE)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def dbfs(val: float) -> float:
    return 20.0 * math.log10(val) if val > 0 else -120.0


def gain(db: float) -> float:
    return 10.0 ** (db / 20.0)


def level(x: np.ndarray, target_rms: float) -> np.ndarray:
    m = rms(x)
    if not math.isfinite(m) or m <= 0:
        raise ValueError("Silent or non-finite audio")
    return x * (target_rms / m)


def resample(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return x.copy()
    g = math.gcd(src_sr, dst_sr)
    return resample_poly(x, dst_sr // g, src_sr // g)


def read_mono(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a sound file and average its channels for Chimera or blind analysis."""
    audio, sample_rate = sf.read(path, dtype="float64", always_2d=True)
    samples = audio.mean(axis=1)
    if not np.isfinite(samples).all():
        raise ValueError("Expected a one-dimensional array of finite mono samples")
    return samples, sample_rate


def apply_master_fir(x: np.ndarray) -> np.ndarray:
    pad = len(_LPF_TAPS) // 2
    xp = np.pad(x, (pad, pad), mode="reflect")
    y = lfilter(_LPF_TAPS, [1.0], xp)
    return y[2 * pad:]


def apply_fades(x: np.ndarray, sec: float = 0.015) -> np.ndarray:
    y = x.copy()
    edge = min(frames(sec), len(y) // 2)
    if edge > 0:
        fade = np.sin(np.linspace(0, np.pi / 2, edge)) ** 2
        y[:edge] *= fade
        y[-edge:] *= fade[::-1]
    return y


def crossfade(parts: list[np.ndarray], sec: float) -> np.ndarray:
    ov = frames(sec)
    if ov < 2 or any(len(p) < 2 * ov for p in parts):
        raise ValueError(f"Segment too short for crossfade {sec}s: {[round(len(p)/SAMPLE_RATE,3) for p in parts]}")
    ang = np.linspace(0, np.pi / 2, ov)
    fi, fo = np.sin(ang), np.cos(ang)
    out = parts[0].copy()
    for nxt in parts[1:]:
        mid = out[-ov:] * fo + nxt[:ov] * fi
        out = np.concatenate([out[:-ov], mid, nxt[ov:]])
    return out


def normalize_peak(x: np.ndarray) -> np.ndarray:
    pk = float(np.max(np.abs(x)))
    return x * ((gain(PEAK_DBFS) - PCM_STEP) / pk)


def masking_features(samples: np.ndarray) -> dict[str, float]:
    hz, power = welch(samples, fs=SAMPLE_RATE, nperseg=4096)
    total = power.sum()
    center = float(np.dot(hz, power) / total)
    return {
        "below_400_hz": float(power[hz < 400].sum() / total),
        "tilt_above_2500_below_1000": float(power[hz > 2500].sum() / power[hz < 1000].sum()),
        "spectral_flatness": float(np.exp(np.mean(np.log(np.maximum(power, 1e-30)))) / power.mean()),
        "spectral_bandwidth": float(np.sqrt(np.dot((hz - center) ** 2, power) / total)),
        "crest_factor": float(np.max(np.abs(samples)) / rms(samples)),
        "presence_3k_8k": float(power[(hz >= 3000) & (hz <= 8000)].sum() / total),
    }


def _build_sweep_bands() -> tuple[tuple[str, float, float], ...]:
    out: list[tuple[str, float, float]] = []
    for bpo, tag, shifts in (
        (1, "oct", (0.0, 0.25, 0.5, 0.75)),
        (2, "ho", (0.0, 0.25, 0.5, 0.75)),
        (3, "o3", (0.0, 1.0 / 3.0, 2.0 / 3.0)),
        (4, "o4", (0.0, 0.5)),
        (6, "o6", (0.0, 0.25, 0.5, 0.75)),
        (8, "o8", (0.0, 0.5)),
        (12, "o12", (0.0, 0.5)),
    ):
        k_lo = int(math.floor(bpo * math.log2(63.0 / 1000.0)))
        k_hi = int(math.ceil(bpo * math.log2(18000.0 / 1000.0)))
        half = 2.0 ** (0.5 / bpo)
        for sh in shifts:
            s_tag = f"{tag}_{int(round(sh * 100))}"
            for k in range(k_lo, k_hi + 1):
                fc = 1000.0 * (2.0 ** ((k + sh) / bpo))
                lo, hi = fc / half, min(24000.0, fc * half)
                if lo >= 40.0 and hi <= 24000.0 and hi - lo >= 15.0:
                    out.append((f"{s_tag}_{int(round(fc))}", lo, hi))
    for nmel in (24, 40):
        mlo = 2595.0 * math.log10(1.0 + 50.0 / 700.0)
        mhi = 2595.0 * math.log10(1.0 + 22000.0 / 700.0)
        me = 700.0 * (10.0 ** (np.linspace(mlo, mhi, nmel + 1) / 2595.0) - 1.0)
        for i in range(nmel):
            out.append((f"mel{nmel}_{i}", float(me[i]), float(me[i + 1])))
    bark_edges = (
        20, 100, 200, 300, 400, 510, 630, 770, 920, 1080, 1270, 1480, 1720,
        2000, 2320, 2700, 3150, 3700, 4400, 5300, 6400, 7700, 9500, 12000, 15500, 20000,
    )
    for i in range(len(bark_edges) - 1):
        out.append((f"bark_{i}", float(bark_edges[i]), float(bark_edges[i + 1])))
    for f0 in range(0, 22000, 500):
        out.append((f"lin500_{f0}", float(max(40, f0)), float(f0 + 500)))
    for lo, hi in (
        (50, 125), (80, 250), (125, 250), (250, 500), (300, 600), (400, 800), (500, 1000),
        (600, 1200), (800, 1600), (1000, 2000), (1189.21, 1681.79), (1250, 2500), (1500, 3000),
        (2000, 4000), (2500, 5000), (3000, 6000), (3000, 8000), (4000, 8000),
        (5607.69, 5961.68), (5656.85, 5993.23),
        (6000, 12000), (8000, 16000), (10000, 20000), (11314, 22627), (13454.34, 15101.99), (16000, 24000),
    ):
        out.append((f"br_{int(lo)}_{int(hi)}", float(lo), float(hi)))
    return tuple(out)


_SWEEP_BANDS = _build_sweep_bands()


def masking_band_aucs_multires(mix_signals: list[np.ndarray], masked_flags: list[bool]) -> dict[str, dict[str, float]]:
    m = np.array(masked_flags, dtype=bool)
    cnt = int(m.sum())
    denom = cnt * (len(mix_signals) - cnt)
    out: dict[str, dict[str, float]] = {}
    modes: list[tuple[str, object]] = [(f"W{n}", n) for n in (1024, 2048, 4096, 8192, 16384)] + [
        ("FFT_RECT", "rect"),
        ("FFT_HANN", "hann"),
    ]
    n_samples = len(mix_signals[0])
    fhz = rfftfreq(n_samples, 1.0 / SAMPLE_RATE)
    flo = np.array([int(np.searchsorted(fhz, lo, side="left")) for _, lo, _ in _SWEEP_BANDS])
    fhi = np.array([int(np.searchsorted(fhz, hi, side="right")) for _, _, hi in _SWEEP_BANDS])
    for mode_name, spec in modes:
        if spec in ("rect", "hann"):
            rows = []
            for signal in mix_signals:
                x = np.asarray(signal, dtype=np.float64)
                pw = np.abs(rfft(x)) ** 2 if spec == "rect" else np.abs(rfft(x * np.hanning(len(x)))) ** 2
                total_pw = pw.sum()
                # Sum the band directly to preserve stopband power below the precision of a prefix difference.
                rows.append([float(pw[lo_i:hi_i].sum() / total_pw) for lo_i, hi_i in zip(flo, fhi)])
            arr = np.array(rows)
            out[mode_name] = {
                _SWEEP_BANDS[ci][0]: float((rankdata(arr[:, ci])[m].sum() - cnt * (cnt + 1) / 2) / denom)
                for ci in range(len(_SWEEP_BANDS))
            }
        else:
            hz, _ = welch(mix_signals[0], fs=SAMPLE_RATE, nperseg=int(spec))
            df = hz[1] - hz[0]
            blo = np.maximum(0.0, hz - 0.5 * df)
            bhi = np.minimum(SAMPLE_RATE / 2.0, hz + 0.5 * df)
            bw = np.maximum(bhi - blo, 1e-12)
            Mb = np.zeros((len(_SWEEP_BANDS), len(hz)), dtype=np.float64)
            Mf = np.zeros((len(_SWEEP_BANDS), len(hz)), dtype=np.float64)
            for bi, (_, lo, hi) in enumerate(_SWEEP_BANDS):
                Mb[bi, (hz >= lo) & (hz <= hi)] = 1.0
                Mf[bi] = np.maximum(0.0, np.minimum(bhi, hi) - np.maximum(blo, lo)) / bw
            ab = np.flatnonzero(Mb.sum(axis=1) > 0)
            af = np.flatnonzero(Mf.sum(axis=1) > 0)
            M_all = np.vstack([Mb[ab], Mf[af]])
            names = [f"B:{_SWEEP_BANDS[int(i)][0]}" for i in ab] + [f"F:{_SWEEP_BANDS[int(i)][0]}" for i in af]
            rows = []
            for x in mix_signals:
                _, pw = welch(x, fs=SAMPLE_RATE, nperseg=int(spec))
                rows.append((M_all @ pw) / pw.sum())
            arr = np.array(rows)
            out[mode_name] = {
                names[ci]: float((rankdata(arr[:, ci])[m].sum() - cnt * (cnt + 1) / 2) / denom)
                for ci in range(len(names))
            }
    return out


def masking_aucs(mix_signals: list[np.ndarray], masked_flags: list[bool]) -> dict[str, float]:
    feats = [masking_features(x) for x in mix_signals]
    m = np.array(masked_flags, dtype=bool)
    cnt = int(m.sum())
    return {
        k: float((rankdata([r[k] for r in feats])[m].sum() - cnt * (cnt + 1) / 2) / (cnt * (len(feats) - cnt)))
        for k in feats[0]
    }


def envelope_modulation(samples: np.ndarray, sr: int, lo: float, hi: float) -> tuple[float, float, float]:
    """Measure the locked window envelope's peak rate, concentration, and depth."""
    hop = sr // 200
    n = len(samples) // hop
    env = np.sqrt(np.mean(samples[:n * hop].reshape(n, hop) ** 2, axis=1))
    strong = env[env > 0.15 * np.percentile(env, 95)]
    depth = float((np.percentile(strong, 90) - np.percentile(strong, 10)) /
                  max(np.percentile(strong, 90) + np.percentile(strong, 10), 1e-12)) if len(strong) else 0.0
    if len(env) < 64:
        return 0.0, 0.0, depth
    f, p = welch(env, fs=200, nperseg=min(len(env), 200), detrend="linear")
    band = (f >= lo) & (f <= hi)
    fb, pb = f[band], p[band]
    if not len(pb) or pb.sum() <= 1e-20:
        return 0.0, 0.0, depth
    pk = int(np.argmax(pb))
    conc = float(pb[max(0, pk - 1):pk + 2].sum() / pb.sum())
    return float(fb[pk]), conc, depth


_F0_RATE = 10000


_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def autocorrelation_f0_vocal(samples: np.ndarray, sample_rate: int, fmin: float = 80.0, fmax: float = 550.0):
    x = resample(np.asarray(samples, dtype=np.float64), sample_rate, _F0_RATE)
    width, hop = 400, 100
    if len(x) < width:
        return np.empty(0), np.empty(0)
    fr = np.lib.stride_tricks.sliding_window_view(x, width)[::hop]
    centered = fr - fr.mean(axis=1, keepdims=True)
    energy = np.pad(np.cumsum(centered ** 2, axis=1), ((0, 0), (1, 0)))
    frame_rms = np.sqrt(energy[:, -1] / width)
    min_lag = int(_F0_RATE / fmax)
    max_lag = int(np.ceil(_F0_RATE / fmin))
    lags = np.arange(max_lag + 2)
    nfft = next_fast_len(2 * width - 1)
    spec = rfft(centered, n=nfft, axis=1)
    corr = irfft(np.abs(spec) ** 2, n=nfft, axis=1)[:, :len(lags)]
    ov = energy[:, width - lags] * (energy[:, -1:] - energy[:, lags])
    corr /= np.sqrt(np.maximum(ov, 1e-24))
    sl = corr[:, min_lag:max_lag + 1]
    peaks = (sl > corr[:, min_lag - 1:max_lag]) & (sl >= corr[:, min_lag + 1:max_lag + 2])
    strongest = np.max(np.where(peaks, sl, 0.0), axis=1, keepdims=True)
    cand = peaks & (sl >= np.maximum(0.62, 0.90 * strongest))
    voiced = cand.any(axis=1) & (frame_rms > max(1e-5, 0.06 * np.percentile(frame_rms, 90)))
    idx = np.flatnonzero(voiced)
    lag = min_lag + cand[idx].argmax(axis=1)
    left, ctr, right = corr[idx, lag - 1], corr[idx, lag], corr[idx, lag + 1]
    denom = left - 2 * ctr + right
    shift = np.where(np.abs(denom) > 1e-12, 0.5 * (left - right) / np.where(np.abs(denom) > 1e-12, denom, 1.0), 0.0)
    freq = np.full(len(fr), np.nan)
    freq[idx] = _F0_RATE / (lag + shift)
    times = (np.arange(len(fr)) * hop + width / 2) / _F0_RATE
    return times, freq


def midi_to_note(midi_int: int) -> str:
    return f"{_NOTE_NAMES[midi_int % 12]}{midi_int // 12 - 1}"


def measure_pitch_note(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> dict:
    _, pitch = autocorrelation_f0_vocal(samples, sample_rate)
    v = pitch[np.isfinite(pitch)]
    if len(v) < 3:
        raise ValueError("Too few voiced frames")
    f0 = float(np.median(v))
    midi = 69.0 + 12.0 * math.log2(f0 / 440.0)
    nearest = round(midi)
    return {
        "pitch_note": midi_to_note(nearest),
        "f0_hz": round(f0, 2),
        "gt_midi": round(midi, 3),
        "offset_cents": round((midi - nearest) * 100.0, 2),
        "voiced_frames": int(len(v)),
    }


def verify_anchor_competition(anchor_id: str, stem: np.ndarray, lead_midi: float, backing_midi: float) -> dict:
    delta_f0 = backing_midi - lead_midi
    if not 3.0 <= abs(delta_f0) <= 7.0:
        raise ValueError(f"{anchor_id}: lead={lead_midi:.2f}, backing={backing_midi:.2f}, delta {delta_f0:+.2f} st outside [3.0, 7.0]")
    width, nfft = frames(0.04), 16384
    last_start = len(stem) - width
    count = (last_start + frames(0.01) - 1) // frames(0.01) + 1
    starts = np.linspace(0, last_start, count, dtype=int)
    segs = np.lib.stride_tricks.sliding_window_view(stem, width)[starts]
    mag = np.abs(rfft(segs * np.hanning(width), n=nfft))
    hz = rfftfreq(nfft, 1.0 / SAMPLE_RATE)
    delta = 69.0 + 12.0 * np.log2(np.maximum(hz[1:-1], 1.0) / 440.0) - lead_midi
    signed = delta * np.sign(delta_f0)
    band = (signed >= 3.0) & (signed <= 7.0)
    peaks = (mag[:, 1:-1] > mag[:, :-2]) & (mag[:, 1:-1] >= mag[:, 2:])
    cand = np.where(peaks & band, mag[:, 1:-1], 0.0)
    bins = np.argmax(cand, axis=1) + 1
    rows = np.arange(count)
    pk = cand[rows, bins - 1]
    rel = pk / np.maximum(mag.max(axis=1), 1e-12)
    min_rel_db = dbfs(float(rel.min()))
    med_delta = float(np.median(69.0 + 12.0 * np.log2((bins * hz[1]) / 440.0) - lead_midi))
    if min_rel_db < -14.0:
        raise ValueError(f"{anchor_id}: competing spectral peak min_rel_db={min_rel_db:.2f} < -14.0 dB")
    return {
        "backing_f0_delta_st": round(delta_f0, 3),
        "peak_delta_median_st": round(med_delta, 3),
        "min_peak_relative_db": round(min_rel_db, 2),
    }


class SourceLedger:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.by_hash: dict[str, list[dict]] = defaultdict(list)
        self.files: dict[str, dict] = {}
        self.intervals: list[dict] = []

    def _register(self, rel: str) -> dict:
        if rel not in self.files:
            relative = PurePosixPath(rel)
            p = (self.root / relative).resolve()
            if (relative.is_absolute() or relative.as_posix() != rel or ".." in relative.parts
                    or "\\" in rel or ":" in rel or not p.is_relative_to(self.root)):
                raise ValueError("Expected a relative VocalSet path inside the staging root")
            if not p.is_file():
                raise FileNotFoundError(f"Missing VocalSet file: {rel}")
            with p.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            info = sf.info(p)
            self.files[rel] = {
                "path": rel, "sha256": digest,
                "sample_rate": info.samplerate, "source_frames": info.frames,
            }
        return self.files[rel]

    def read(self, track_id: str, role: str, clip: Clip) -> np.ndarray:
        meta = self._register(clip.rel)
        sr = meta["sample_rate"]
        s0, s1 = round(clip.start * sr), round(clip.end * sr)
        if not 0 <= s0 < s1 <= meta["source_frames"]:
            raise ValueError(f"Invalid interval [{clip.start}, {clip.end}] for {clip.rel} (dur={meta['source_frames']/sr:.2f}s)")
        for prev in self.by_hash[meta["sha256"]]:
            if max(s0, prev["start_frame"]) < min(s1, prev["end_frame"]):
                raise ValueError(
                    f"SOURCE OVERLAP: {clip.rel} [{clip.start:.2f}-{clip.end:.2f}] in {track_id}:{role} "
                    f"overlaps {prev['track_id']}:{prev['role']} [{prev['start_sec']:.2f}-{prev['end_sec']:.2f}]"
                )
        rec = {
            "track_id": track_id, "role": role, "rel": clip.rel,
            "start_frame": s0, "end_frame": s1,
            "start_sec": round(s0 / sr, 4), "end_sec": round(s1 / sr, 4),
        }
        with sf.SoundFile(self.root / clip.rel) as sfh:
            sfh.seek(s0)
            data = sfh.read(s1 - s0, dtype="float64", always_2d=True).mean(axis=1)
        if len(data) != s1 - s0:
            raise ValueError(f"Short source read: {clip.rel}")
        samples = resample(data, sr, SAMPLE_RATE)
        self.by_hash[meta["sha256"]].append(rec)
        self.intervals.append(rec)
        return samples


def check_task_audio(task_dir: Path) -> dict:
    """Measure the actual PCM files against the audio and masking gates."""
    from .u2_spec import MIX_SPECS, WINDOW_SPECS

    input_dir = Path(task_dir) / "input"
    mix_durations = {spec.id: MIX_SECONDS for spec in MIX_SPECS}
    durations = {**mix_durations, EVENT_TRACK: EVENT_TRACK_SECONDS, WINDOW_TRACK: WINDOW_TRACK_SECONDS}
    expected_wavs = {f"{track}.wav" for track in durations}
    errors = [f"Unexpected audio file: {name}" for name in sorted(
        {path.name for path in input_dir.glob("*.wav")} - expected_wavs
    )]
    files = {}
    mix_signals = []
    window_centers = {}
    total_frames = 0
    for track_id, duration in durations.items():
        filename = f"{track_id}.wav"
        path = input_dir / filename
        try:
            info = sf.info(path)
        except (OSError, RuntimeError):
            errors.append(f"Missing or unreadable audio: input/{filename}")
            continue
        if (info.samplerate, info.channels, info.subtype, info.format) != (SAMPLE_RATE, 1, SUBTYPE, "WAV"):
            errors.append(f"{filename}: expected 48000 Hz mono PCM_24 WAV")
            continue
        if info.frames != frames(duration):
            errors.append(f"{filename}: expected {frames(duration)} frames, got {info.frames}")
            continue
        try:
            samples, _ = sf.read(path, dtype="float64")
        except (OSError, RuntimeError):
            errors.append(f"Unreadable audio data: input/{filename}")
            continue
        if samples.shape != (info.frames,) or not np.isfinite(samples).all() or not np.any(samples):
            errors.append(f"{filename}: incomplete, silent or non-finite audio")
            continue
        total_frames += info.frames
        peak_dbfs = dbfs(float(np.max(np.abs(samples))))
        rms_dbfs = dbfs(rms(samples))
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        files[track_id] = {
            "path": f"input/{filename}", "sample_rate": info.samplerate, "channels": info.channels,
            "subtype": info.subtype, "frames": info.frames, "duration_sec": duration,
            "peak_dbfs": round(peak_dbfs, 6), "rms_dbfs": round(rms_dbfs, 6), "sha256": digest,
        }
        if peak_dbfs > -1.49:
            errors.append(f"{filename}: peak {peak_dbfs:.6f} dBFS exceeds -1.49 dBFS")
        if track_id in mix_durations:
            mix_signals.append(samples)
            if abs(rms_dbfs - MIX_RMS_DBFS) > 0.10:
                errors.append(f"{filename}: RMS {rms_dbfs:.6f} dBFS outside -18.00 ± 0.10 dBFS")
        elif track_id == WINDOW_TRACK:
            for window in WINDOW_SPECS:
                center_rms = dbfs(rms(samples[frames(window.start):frames(window.end)]))
                window_centers[window.id] = round(center_rms, 6)
                if abs(center_rms - MIX_RMS_DBFS) > 0.20:
                    errors.append(f"{window.id}: RMS {center_rms:.6f} dBFS outside -18.00 ± 0.20 dBFS")
    if total_frames != sum(map(frames, durations.values())) or total_frames > frames(180.0):
        errors.append("Expected 94.80 s of verified audio within the 180.0 s budget")

    core = {}
    band_sweep = None
    if len(mix_signals) == len(mix_durations):
        masked = [spec.prominence == "伴奏掩蔽" for spec in MIX_SPECS]
        core = masking_aucs(mix_signals, masked)
        misses = {name: auc for name, auc in core.items() if not 0.35 < auc < 0.65}
        if len(core) != 6 or misses:
            errors.append(f"Core masking AUC gate failed: {misses}")
        aucs = masking_band_aucs_multires(mix_signals, masked)
        perfect = {
            mode: {band: auc for band, auc in values.items() if auc <= 0.01 or auc >= 0.99}
            for mode, values in aucs.items()
        }
        standard_modes = ("W1024", "W2048", "W4096", "W8192")
        separations = defaultdict(set)
        for mode, bands in perfect.items():
            for band in bands:
                separations[band.removeprefix("B:").removeprefix("F:")].add(mode)
        repeated = {band: sorted(modes) for band, modes in sorted(separations.items()) if len(modes) >= 3}
        standard_count = sum(len(perfect[mode]) for mode in standard_modes)
        band_sweep = {
            "band_count": len(_SWEEP_BANDS),
            "checks_by_mode": {mode: len(values) for mode, values in aucs.items()},
            "perfect_by_mode": {mode: len(values) for mode, values in perfect.items()},
            "w1024_w8192_perfect_count": standard_count,
            "three_or_more_estimators": repeated,
        }
        if len(_SWEEP_BANDS) != 846 or standard_count or repeated:
            errors.append(f"Masking band sweep failed: {band_sweep}")
    return {
        "ok": not errors, "errors": errors, "files": files, "total_duration_sec": total_frames / SAMPLE_RATE,
        "window_center_rms_dbfs": window_centers, "masking_aucs": core, "band_sweep": band_sweep,
    }
