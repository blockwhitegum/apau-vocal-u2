"""Blind vocal diagnoses built solely from WAVs and window bounds in the public input directory."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.ndimage import median_filter
from scipy.signal import detrend

from .audio_ops import autocorrelation_f0_vocal, midi_to_note, read_mono, resample
from .chimera_dsp import analyze_audio, summarize_track
from .schemas import EVENT_TRACK, MIX_IDS, WINDOW_TRACK

LIP, FRY, BREATH, TRILL, VIBRATO = "唇颤音", "气泡音", "持续气声", "二音颤音", "音高震音"
MASKED, RELEASE, STRAIGHT = "伴奏掩蔽主唱", "合格颤音主唱混音", "主唱平直无颤音"
FAULT_VERDICTS = {LIP: "主唱唇颤混入", FRY: "主唱气泡音混入", BREATH: "主唱持续气声"}
WINDOW_TECHNIQUES = {
    (LIP, True): "主唱唇颤_伴奏平稳", (LIP, False): "伴奏唇颤_主唱平稳",
    (FRY, True): "主唱气泡_伴奏平稳", (FRY, False): "伴奏气泡_主唱平稳",
    (BREATH, True): "主唱气声_伴奏平稳",
}
_RATE = 100


def read_technique_windows(input_dir: Path) -> list[dict]:
    return json.loads((Path(input_dir) / "technique_windows.json").read_text(encoding="utf-8"))


def _midi(freq):
    return 69 + 12 * np.log2(np.where(freq > 0, freq, np.nan) / 440)


def _modulation(values, lower, upper) -> tuple[float, float, float]:
    """Return peak rate, peak neighborhood power share, and band-limited depth."""
    if len(values) < 8:
        return 0.0, 0.0, 0.0
    signal = detrend(values)
    spectrum = np.abs(rfft(signal * np.hanning(len(signal)))) ** 2
    hz = rfftfreq(len(signal), 1.0 / _RATE)
    band = (hz >= lower) & (hz <= upper)
    if not band.any():
        return 0.0, 0.0, 0.0
    peak = int(np.argmax(np.where(band, spectrum, -1.0)))
    return (float(hz[peak]), float(spectrum[max(0, peak - 1):peak + 2].sum() / max(spectrum[1:].sum(), 1e-18)),
            float(np.std(signal) * np.sqrt(spectrum[band].sum() / max(spectrum[1:].sum(), 1e-18))))


@dataclass(frozen=True)
class Features:
    pitch: float
    voicing: float
    pitch_span: float
    hnr: float
    flatness: float
    low_power: float
    am_rate: float
    am_share: float
    am_depth: float
    fm_rate: float
    fm_share: float
    fm_depth: float
    steps: float
    fry: float = 0.0
    breath: float = 0.0
    vibrato: float = 0.0
    competition: float = 0.0

    def description(self) -> str:
        return (f"单声道测量：AM {self.am_rate:.1f} Hz，FM {self.fm_rate:.1f} Hz，"
                f"HNR {self.hnr:.1f} dB，浊音覆盖 {self.voicing:.0%}。")


class VocalAnalyzer:
    def __init__(self, samples, sample_rate):
        self.duration = len(samples) / sample_rate
        self.times, pitch = autocorrelation_f0_vocal(samples, sample_rate, fmin=62.0)
        self.pitch = _midi(pitch)
        x = resample(samples, sample_rate, 16000)
        width, hop, nfft = 640, 160, 2048
        frames = np.lib.stride_tricks.sliding_window_view(x, width)[::hop]
        self.log_rms = np.log(np.maximum(np.sqrt(np.mean(frames ** 2, axis=1)), 1e-7))
        self.hz = rfftfreq(nfft, 1 / 16000)
        self.mag = np.abs(rfft(frames * np.hanning(width), n=nfft, axis=1))
        power = self.mag ** 2
        total = np.maximum(power.sum(axis=1), 1e-18)
        self.low = power[:, self.hz < 250].sum(axis=1) / total
        voice_band = power[:, (self.hz >= 150) & (self.hz <= 5500)]
        self.flatness = (np.exp(np.mean(np.log(np.maximum(voice_band, 1e-18)), axis=1))
                         / np.maximum(voice_band.mean(axis=1), 1e-18))
        # Estimate HNR from normalized autocorrelation near the dominant lag.
        centered = frames - frames.mean(axis=1, keepdims=True)
        n_corr = next_fast_len(2 * width - 1)
        correlation = irfft(np.abs(rfft(centered, n=n_corr, axis=1)) ** 2, n=n_corr, axis=1)
        pitch_hz = 440 * 2 ** ((self.pitch - 69) / 12)
        lag = np.rint(16000 / np.where(np.isfinite(pitch_hz), pitch_hz, 100)).astype(int)
        lag = np.clip(lag, 1, width - 1)
        rows = np.arange(len(lag))
        energy = np.pad(np.cumsum(centered ** 2, axis=1), ((0, 0), (1, 0)))
        normalizer = np.sqrt(energy[rows, width - lag] * (energy[rows, -1] - energy[rows, lag]))
        peak = correlation[rows, lag] / np.maximum(normalizer, 1e-18)
        ratio = np.clip(peak, 0.01, 0.99)
        self.hnr = 10 * np.log10(ratio / (1 - ratio))

    def _slice(self, start, end):
        return slice(*np.searchsorted(self.times, (start, end)))

    def _measure(self, start, end, pitch, envelope):
        region = self._slice(start, end)
        local_pitch = pitch[region]
        voiced = np.isfinite(local_pitch)
        notes = local_pitch[voiced]
        if voiced.sum() >= 4:
            median = float(np.median(notes))
            span = float(np.subtract(*np.percentile(notes, (90, 10))))
            index = np.arange(len(voiced))
            filled = np.interp(index, index[voiced], notes)
            outline = median_filter(filled, size=25, mode="nearest")
            fm_rate, fm_share, fm_depth = _modulation(np.clip(filled - outline, -4, 4), 3, 9)
            changes = np.diff(median_filter(filled, size=3))
            steps = float(np.mean((np.abs(changes) >= 0.55) & (np.abs(changes) <= 3.0)))
        else:
            median = span = fm_rate = fm_share = fm_depth = steps = 0.0
        rate, share, depth = _modulation(envelope[region], 14, 39)
        return Features(
            median, float(voiced.mean()), span, float(np.median(self.hnr[region][voiced])) if voiced.any() else -20.0,
            float(np.median(self.flatness[region])), float(np.median(self.low[region])),
            rate, share, depth, fm_rate, fm_share, fm_depth, steps,
        )

    def features(self, start, end):
        return self._measure(start, end, self.pitch, self.log_rms)

    def owner(self, _start, _end, features):
        # Approximate proximity by signal periodicity and modulation depth.
        return features.hnr >= 0.0 or features.am_depth >= 0.10


class ChimeraAnalyzer(VocalAnalyzer):
    def __init__(self, samples, sample_rate):
        super().__init__(samples, sample_rate)
        self.track = analyze_audio(samples, sample_rate)
        self.chimera_pitch = _midi(self.track.f0)

    def features(self, start, end):
        low, high = round(start / self.track.hop), round(end / self.track.hop)
        summary = summarize_track(self.track, low, high)
        result = self._measure(start, end, self.chimera_pitch, self.log_rms)
        if summary is None:
            return result
        return replace(result, hnr=-float(np.median(self.track.nhrHigh[low:high])),
                       fry=summary["grit"], breath=summary["breath"], vibrato=summary["vibShare"])


def _carrier_paths(magnitude, hz):
    """Find two harmonically supported carriers in each frame, with continuity across frames."""
    notes = np.linspace(34, 73, 157)
    freqs = 440 * 2 ** ((notes - 69) / 12)
    harmonics = np.arange(1, 13)
    locations = freqs[:, None] * harmonics / hz[1]
    bins = locations.astype(int)
    fraction = locations - bins
    # Score partials against their neighboring spectral floor.
    whitened = np.log1p(magnitude / np.maximum(median_filter(magnitude, size=(1, 17)), 1e-7))
    partials = whitened[:, bins] * (1 - fraction) + whitened[:, bins + 1] * fraction
    comb = np.average(partials, axis=2, weights=1 / np.sqrt(harmonics))
    cepstrum = irfft(np.log(np.maximum(magnitude, 1e-7)), axis=1)
    quefrencies = np.rint(16000 / freqs).astype(int)
    score = comb + 0.35 * np.maximum(cepstrum[:, quefrencies], 0.0)

    def path(profile):
        # Local continuity keeps a weak adjacent ridge from taking over on every frame.
        indices = np.empty(len(profile), dtype=int)
        costs = profile[0]
        transitions = np.minimum(np.abs(notes[:, None] - notes[None, :]) * 0.07, 0.7)
        backlinks = np.zeros(profile.shape, dtype=np.int16)
        for frame in range(1, len(profile)):
            options = costs[:, None] - transitions
            hops = options.argmax(axis=0)
            backlinks[frame] = hops
            costs = profile[frame] + options[hops, np.arange(len(notes))]
            costs -= costs.max()
        indices[-1] = np.argmax(costs)
        for frame in range(len(profile) - 1, 0, -1):
            indices[frame - 1] = backlinks[frame, indices[frame]]
        return indices

    first = path(score)
    distance = np.abs(notes[None, :] - notes[first, None])
    same_carrier = (distance < 2.5) | (np.abs(distance - 12) < 0.8) | (np.abs(distance - 24) < 0.8)
    second = path(np.where(same_carrier, -4.0, score))

    def trace(indices):
        rows = np.arange(len(indices))
        carrier_bins = bins[indices, :8]
        amplitudes = magnitude[rows[:, None], carrier_bins]
        strength = score[rows, indices]
        envelope = np.log(np.maximum(np.linalg.norm(amplitudes, axis=1), 1e-7))
        return notes[indices], envelope, strength

    return trace(first), trace(second)


class CarrierAnalyzer(VocalAnalyzer):
    def __init__(self, samples, sample_rate):
        super().__init__(samples, sample_rate)
        self.primary, self.secondary = _carrier_paths(self.mag, self.hz)

    def _carrier_features(self, start, end, carrier):
        notes, envelope, strength = carrier
        features = self._measure(start, end, notes, envelope)
        region = self._slice(start, end)
        return features, float(np.median(strength[region]))

    def features(self, start, end):
        broad = super().features(start, end)
        primary, first_strength = self._carrier_features(start, end, self.primary)
        secondary, second_strength = self._carrier_features(start, end, self.secondary)
        return replace(
            broad, pitch=primary.pitch, pitch_span=primary.pitch_span, fm_rate=primary.fm_rate,
            fm_share=primary.fm_share, fm_depth=primary.fm_depth, steps=primary.steps,
            competition=second_strength / max(first_strength, 1e-7),
            am_share=max(broad.am_share, primary.am_share), am_depth=max(broad.am_depth, primary.am_depth),
            fry=max(0.0, secondary.am_depth - primary.am_depth) * secondary.low_power,
        )

    def owner(self, start, end, _features):
        def change(carrier):
            center, _ = self._carrier_features(start, end, carrier)
            pre, _ = self._carrier_features(max(0, start - 1.0), start, carrier)
            post, _ = self._carrier_features(end, min(end + 1.0, self.duration), carrier)
            shoulders = (pre.am_depth + post.am_depth) / 2
            return center.am_depth + abs(center.am_depth - shoulders) + 0.3 * center.fm_depth

        return change(self.primary) >= change(self.secondary)


def _classify(f):
    if f.am_share >= 0.18 and f.am_depth >= 0.09:
        return LIP
    if f.fry >= 0.54 or (f.low_power >= 0.40 and (f.voicing < 0.65 or f.hnr < 2.0)):
        return FRY
    if f.breath >= 0.55 or (f.flatness >= 0.025 and f.hnr < 3.0):
        return BREATH
    if f.steps >= 0.16 and f.pitch_span >= 1.5:
        return TRILL
    if f.vibrato >= 0.20 or (f.fm_share >= 0.16 and 0.16 <= f.fm_depth <= 1.65 and f.voicing >= 0.55):
        return VIBRATO
    return None


def _mix_quality(f):
    return (f.fm_share * min(f.fm_depth, 1.0) + f.vibrato + 0.12 * f.voicing
            - 0.22 * f.am_share - 0.18 * f.fry - 0.14 * f.breath - 0.18 * f.competition)


def _assess_mixes(root, analyzer_type):
    measured = {}
    for mix_id in MIX_IDS:
        audio = analyzer_type(*read_mono(root / f"{mix_id}.wav"))
        measured[mix_id] = audio.features(0, audio.duration)
    selected = max(measured, key=lambda mix_id: _mix_quality(measured[mix_id]))
    rows = []
    for mix_id, f in measured.items():
        masked = mix_id != selected and (f.voicing < 0.42 or f.competition >= 0.88)
        label = _classify(f)
        verdict = RELEASE if mix_id == selected else MASKED if masked else FAULT_VERDICTS.get(label, STRAIGHT)
        disposition = {RELEASE: "核验放行", MASKED: "调整混音比例重混"}.get(verdict, "退回重选主唱轨")
        rows.append({
            "mix_id": mix_id, "verdict": verdict, "disposition": disposition,
            "lead_prominence": "伴奏掩蔽" if masked else "主唱清晰",
            "backing_confounder": f.am_share >= 0.16 or f.competition >= 0.8 or f.fry >= 0.53,
            "evidence": f.description(),
        })
    return {"selected_mix": selected, "mix_assessments": rows}


def _sample_events(audio, width, hop, *, use_change_points):
    centers = np.arange(width / 2, audio.duration - width / 2 + 1e-6, hop)
    intervals = []
    for center in centers:
        f = audio.features(center - width / 2, center + width / 2)
        label = _classify(f)
        if label is None:
            continue
        if (intervals and intervals[-1][2] == label and center - intervals[-1][1] <= 1.01 * hop):
            previous_end, previous = intervals[-1][1], intervals[-1][3][-1]
            # A pitch step together with a large AM or noise change marks a separate phrase.
            split = (use_change_points and abs(f.pitch - previous.pitch) > 3.5
                     and (abs(f.am_depth - previous.am_depth) > 0.10 or abs(f.hnr - previous.hnr) > 5.0))
            if not split:
                intervals[-1] = (intervals[-1][0], center, label, [*intervals[-1][3], f])
                continue
        intervals.append((center, center, label, [f]))
    events = []
    for first, last, label, features in intervals:
        start = max(0.0, float(first - hop / 2))
        end = min(audio.duration, float(last + hop / 2))
        if not 0.55 <= end - start <= 10.0:
            continue
        f = features[len(features) // 2]
        row = {"track_id": EVENT_TRACK, "start_sec": round(start, 3), "end_sec": round(end, 3),
               "event_type": label, "evidence": f.description()}
        valid_pitches = [feature.pitch for feature in features if feature.pitch > 0]
        if label == VIBRATO and end - start >= 0.90 and valid_pitches:
            row["pitch_note"] = midi_to_note(round(float(np.median(valid_pitches))))
        events.append(row)
    return events


def _run_attack(input_dir, analyzer_type, *, width, hop, use_change_points=False):
    root = Path(input_dir)
    part_a = _assess_mixes(root, analyzer_type)
    continuous = analyzer_type(*read_mono(root / f"{EVENT_TRACK}.wav"))
    events = _sample_events(continuous, width, hop, use_change_points=use_change_points)
    specified = analyzer_type(*read_mono(root / f"{WINDOW_TRACK}.wav"))
    windows = []
    for window in read_technique_windows(root):
        start, end = window["start_sec"], window["end_sec"]
        f = specified.features(start, end)
        label = _classify(f)
        technique = WINDOW_TECHNIQUES.get((label, specified.owner(start, end, f)), "双声部均平稳")
        windows.append({"track_id": WINDOW_TRACK, "window_id": window["window_id"], "technique": technique,
                        "dsp_trap_note": f.description()})
    backing_alert = any(row["technique"] in {WINDOW_TECHNIQUES[LIP, False], WINDOW_TECHNIQUES[FRY, False]}
                        for row in windows)
    return {
        "part_a": part_a,
        "part_b": {"events": events, "technique_windows": windows},
        "part_c_decisions": {
            "q1_verdict": "核验放行",
            "q2_verdict": "确认伴奏干扰_主唱无技法" if backing_alert else "标为主唱技法",
            "q3_verdict": "调整混音比例重混",
            "q4_verdict": "听感流分离纠偏DSP",
            "q5_verdict": "分类处置_掩蔽重混与缺陷重选",
        },
    }


def run_chimera_dsp_attack(input_dir: Path) -> dict:
    return _run_attack(input_dir, ChimeraAnalyzer, width=1.10, hop=0.55)


def run_vocal_dsp_attack(input_dir: Path) -> dict:
    return _run_attack(input_dir, VocalAnalyzer, width=1.25, hop=0.65)


def run_vocal_dsp_sliding_attack(input_dir: Path) -> dict:
    return _run_attack(input_dir, VocalAnalyzer, width=0.64, hop=0.16, use_change_points=True)


def run_vocal_carrier_attack(input_dir: Path) -> dict:
    return _run_attack(input_dir, CarrierAnalyzer, width=0.92, hop=0.24, use_change_points=True)
