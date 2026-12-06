"""NumPy/SciPy port of Chimera's frame analysis and phrase summaries."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike, NDArray
from scipy import fft, signal
from scipy.special import expit

from .audio_ops import read_mono
from .schemas import note_name_from_midi

FS = 16000
HOP = 160
PITCH_WINDOW = 0.04
KIND = {"silence": 0, "voiced": 1, "noise": 2, "breath": 3, "harsh": 4}
_FFT_SIZE = 2048
_BIN_HZ = FS / _FFT_SIZE
_BATCH = 256
_MAX_CANDIDATES = 5
_MAX_HARMONICS = 64
_NO_VOWEL = 255

VOWEL_NAMES = ("EE", "EH", "AH", "OH", "OO")
VOWEL_IPA = ("i", "e", "ɑ", "o", "u")
_VOWEL_MALE = np.array([[343, 1885], [540, 1594], [677, 1070], [553, 926], [429, 982]])
_VOWEL_FEMALE = np.array([[431, 2100], [567, 1830], [722, 1276], [585, 1065], [463, 1098]])

# Fitted by Chimera's tools/eval/fit.py on VocalSet and EMVD (both CC BY 4.0).
SCALES = {
    "breath": {
        "features": ["nhrHigh", "h1h2"], "mean": [-15.5979, 5.617],
        "scale": [6.5932, 3.9541], "coef": [1.829, 0.9813], "intercept": 0.0505,
        "auc": 0.892, "n": [200, 201],
    },
    "press": {
        "features": ["slope", "alphaRatio", "h1h2"], "mean": [-2.749, -10.6523, 4.4106],
        "scale": [3.3721, 9.2863, 4.0706], "coef": [0.599, 0.8179, -0.8917], "intercept": -0.0401,
        "auc": 0.821, "n": [1093, 1083],
    },
    "ring": {
        "features": ["spr", "ringDb"], "mean": [-18.6253, -20.6128],
        "scale": [11.2584, 10.735], "coef": [-0.116, 1.4467], "intercept": -0.0775,
        "auc": 0.789, "n": [1093, 1083],
    },
    "grit": {
        "features": ["nhrLow", "sub", "h1h2"], "mean": [-27.5232, -10.3715, 4.2644],
        "scale": [7.0673, 3.3251, 4.7346], "coef": [1.8508, 1.2441, -0.6716], "intercept": -1.4088,
        "auc": 0.957, "n": [669, 3194],
    },
}

Float32 = NDArray[np.float32]
Float64 = NDArray[np.float64]


@dataclass
class PitchTrack:
    f0: Float32
    periodicity: Float32
    doubling: Float32


@dataclass
class VoiceTrack:
    """Frame measurements at 10 ms intervals. Formant columns are F1, F2 and F3 in Hz."""

    duration: float
    kind: NDArray[np.uint8]
    level: Float32
    f0: Float32
    note: Float32
    periodicity: Float32
    doubling: Float32
    formants: Float32
    sure: Float32
    vowel: NDArray[np.uint8]
    vowelNear: NDArray[np.uint8]
    slope: Float32
    h1h2: Float32
    alphaRatio: Float32
    spr: Float32
    ringDb: Float32
    nhrLow: Float32
    nhrHigh: Float32
    sub: Float32
    centroid: Float32
    press: Float32
    ring: Float32
    breath: Float32
    grit: Float32
    vibRate: Float32
    vibExtent: Float32
    hop: float = HOP / FS
    vowelNames: tuple[str, ...] = VOWEL_NAMES
    vowelIpa: tuple[str, ...] = VOWEL_IPA

    @property
    def n(self) -> int:
        return self.f0.size

    @property
    def sung(self) -> NDArray[np.bool_]:
        return (self.f0 > 0) & (self.formants[:, 0] > 0) & (self.formants[:, 1] > 0)

    @property
    def weight(self) -> Float32:
        return self.press


def resample(samples: ArrayLike, fs_in: int, fs_out: int) -> Float32:
    """Hann-windowed sinc resampling with Chimera's 32-step kernel table."""
    if fs_in <= 0 or fs_out <= 0:
        raise ValueError("Sample rates must be positive")
    x = np.asarray(samples, dtype=np.float32)
    if fs_in == fs_out:
        return x.copy()
    ratio = fs_in / fs_out
    size = math.floor(x.size / ratio)
    if not size:
        return np.empty(0, dtype=np.float32)
    cutoff = 0.46 * min(1, fs_out / fs_in)
    half = math.ceil(9 / (2 * cutoff))
    time = np.arange((half + 1) * 32 + 1) / 32.0
    table = np.where(
        time < half,
        2 * cutoff * np.sinc(2 * cutoff * time) * (0.5 + 0.5 * np.cos(np.pi * time / half)),
        0.0,
    ).astype(np.float32)
    offsets = np.arange(-half, half + 1)
    if ratio.is_integer():
        kernel = table[np.abs(offsets) * 32].astype(np.float64)
        filtered = signal.fftconvolve(x.astype(np.float64), kernel, mode="same")
        return filtered[::int(ratio)][:size].astype(np.float32)
    output = np.empty(size, dtype=np.float32)
    for start in range(0, size, 8192):
        stop = min(size, start + 8192)
        centers = (np.arange(start, stop) * ratio)[:, None]
        indices = centers.astype(np.int64) + offsets
        lookup = (np.abs(indices - centers) * 32.0 + 0.5).astype(np.int64)
        values = x[np.clip(indices, 0, x.size - 1)].astype(np.float64)
        values[(indices < 0) | (indices >= x.size)] = 0.0
        output[start:stop] = np.sum(values * table[lookup], axis=1)
    return output


def _runs(mask: NDArray[np.bool_]) -> NDArray[np.intp]:
    return np.flatnonzero(np.diff(mask, prepend=False, append=False)).reshape(-1, 2)


def _energy_prefix(x: Float32) -> Float64:
    return np.concatenate(([0.0], np.cumsum(np.square(x, dtype=np.float64))))


def track_pitch(samples: ArrayLike, fs: int = FS, hop: int = HOP, fmin: float = 62, fmax: float = 1250) -> PitchTrack:
    """YIN candidates followed by a Viterbi path with voicing and octave costs."""
    if fs <= 4000 or hop <= 0 or not 0 < fmin < fmax <= fs / 2:
        raise ValueError("Invalid sample rate, hop or pitch range")
    x = np.asarray(samples, dtype=np.float32)
    minimum_lag = max(2, math.floor(fs / fmax))
    maximum_lag = math.ceil(fs / fmin)
    window = math.floor(PITCH_WINDOW * fs + 0.5)
    span = window + maximum_lag
    total = x.size // hop
    result = PitchTrack(*(np.zeros(total, dtype=np.float32) for _ in range(3)))
    if x.size < span:
        return result

    b, a = signal.butter(2, 2000, fs=fs)
    x = signal.lfilter(b, a, x).astype(np.float32)
    x = signal.lfilter(b, a, x[::-1]).astype(np.float32)[::-1]
    windows = sliding_window_view(x, span)[::hop]
    n = windows.shape[0]
    nfft = 1 << span.bit_length()
    lags = np.arange(maximum_lag + 1)
    energy = _energy_prefix(x)
    cand_f = np.zeros((n, _MAX_CANDIDATES), dtype=np.float32)
    cand_c = np.ones_like(cand_f)

    def price(cost, frequency):
        return cost + 0.035 * np.log2(fmax / frequency)

    for begin in range(0, n, _BATCH):
        end = min(n, begin + _BATCH)
        block = windows[begin:end].astype(np.float64)
        correlation = fft.irfft(
            np.conj(fft.rfft(block[:, :window], n=nfft)) * fft.rfft(block, n=nfft),
            n=nfft,
        )[:, :maximum_lag + 1]
        starts = np.arange(begin, end)[:, None] * hop + lags
        squared = energy[starts + window] - energy[starts]
        difference = np.maximum(0.0, squared[:, :1] + squared - 2.0 * correlation)[:, 1:]
        cumulative = np.cumsum(difference, axis=1)
        yin = np.ones((end - begin, maximum_lag + 1))
        np.divide(difference * lags[1:], cumulative, out=yin[:, 1:], where=cumulative > 0)
        center = yin[:, minimum_lag:maximum_lag]
        minima = (center < yin[:, minimum_lag - 1:maximum_lag - 1]) & (center <= yin[:, minimum_lag + 1:])
        minima &= center <= 0.7

        for row, possible in enumerate(minima, begin):
            tau = np.flatnonzero(possible) + minimum_lag
            if not tau.size:
                continue
            values = yin[row - begin]
            left, middle, right = values[tau - 1], values[tau], values[tau + 1]
            divisor = left - 2 * middle + right
            offset = np.divide(0.5 * (left - right), divisor, out=np.zeros_like(middle), where=divisor > 1e-12)
            cost = middle - 0.25 * (left - right) * offset
            pitch = fs / (tau + offset)
            count = min(tau.size, _MAX_CANDIDATES)
            cand_f[row, :count], cand_c[row, :count] = pitch[:count], cost[:count]
            for f, c in zip(pitch[count:], cost[count:]):
                current = price(cand_c[row].astype(np.float64), cand_f[row].astype(np.float64))
                worst = np.argmax(current)
                if price(c, f) < current[worst]:
                    cand_f[row, worst], cand_c[row, worst] = f, c

    # The final state is unvoiced. Invalid candidate slots have infinite local cost.
    voiced = cand_f > 0
    frequency = np.where(voiced, cand_f, 1.0).astype(np.float64)
    local = np.full((n, _MAX_CANDIDATES + 1), 0.42)
    local[:, :-1] = np.where(voiced, price(cand_c, frequency), np.inf)
    log_f = np.log2(frequency)
    transitions = np.full((n - 1, _MAX_CANDIDATES + 1, _MAX_CANDIDATES + 1), 0.18)
    transitions[:, -1, -1] = 0
    transitions[:, :-1, :-1] = np.minimum(0.9, 2.4 * np.abs(log_f[:-1, :, None] - log_f[1:, None, :]))
    back = np.zeros_like(local, dtype=np.int8)
    acc = local[0].astype(np.float32)
    states = np.arange(local.shape[1])
    for frame, transition in enumerate(transitions, 1):
        trial = acc[:, None] + transition
        previous = np.argmin(trial, axis=0)
        acc = (trial[previous, states] + local[frame]).astype(np.float32)
        back[frame] = previous

    state = int(np.argmin(acc))
    shift = math.floor((window + maximum_lag / 2) / (2 * hop) + 0.5)
    for frame in range(n - 1, -1, -1):
        index = frame + shift
        if index < total:
            if state == _MAX_CANDIDATES:
                result.periodicity[index] = max(0.0, 1.0 - float(np.min(cand_c[frame])))
            else:
                f, c = float(cand_f[frame, state]), float(cand_c[frame, state])
                result.f0[index] = f
                result.periodicity[index] = max(0.0, 1.0 - c)
                ratio = f / frequency[frame]
                below = cand_c[frame, voiced[frame] & (ratio > 1.88) & (ratio < 2.12)]
                if below.size:
                    result.doubling[index] = max(0.0, c - float(np.min(below)))
        state = back[frame, state]
    return result


def _smooth(values: Float32 | Float64, valid: NDArray[np.bool_], radius: int, *, median: bool) -> Float32 | Float64:
    """Smooth valid centers using valid neighbors. Even medians take the upper element."""
    if not values.size:
        return values.copy()
    width = 2 * radius + 1
    include = sliding_window_view(np.pad(valid, radius), width)
    windows = sliding_window_view(np.pad(values, radius), width)
    count = np.count_nonzero(include, axis=1)
    if median:
        ordered = np.sort(np.where(include, windows, np.inf), axis=1)
        filtered = ordered[np.arange(values.size), count // 2]
    else:
        filtered = np.sum(np.where(include, windows, 0.0), axis=1, dtype=np.float64) / np.maximum(1, count)
    return np.where(valid, filtered, values).astype(values.dtype)


def _burg_roots(windows: Float64, order: int = 10) -> NDArray[np.complex128]:
    forward, backward = windows.copy(), windows.copy()
    coefficients = np.zeros((windows.shape[0], order + 1))
    coefficients[:, 0] = 1.0
    for m in range(1, order + 1):
        f = forward[:, m:]
        b = backward[:, m - 1:-1]
        numerator = -2.0 * np.einsum("ij,ij->i", f, b)
        denominator = np.einsum("ij,ij->i", f, f) + np.einsum("ij,ij->i", b, b)
        reflection = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-30)
        k = reflection[:, None]
        coefficients[:, 1:m] += k * coefficients[:, m - 1:0:-1]
        new_backward = b + k * f
        f += k * b
        backward[:, m:] = new_backward
        coefficients[:, m] = reflection
    companion = np.zeros((windows.shape[0], order, order))
    companion[:, 0, :] = -coefficients[:, 1:]
    companion[:, np.arange(1, order), np.arange(order - 1)] = 1
    return np.linalg.eigvals(companion)


def _track_formants(x: Float32, f0: Float32, ceiling: int) -> Float32:
    output = np.zeros((f0.size, 3), dtype=np.float32)
    if not np.any(f0 > 0):
        return output
    fs = 2 * ceiling
    y = resample(x, FS, fs)
    y[1:] = y[1:] - math.exp(-2 * math.pi * 50 / fs) * y[:-1].astype(np.float64)
    length = math.floor(0.05 * fs + 0.5)
    u = (np.arange(length) + 0.5) / length - 0.5
    edge = math.exp(-12)
    gaussian = (np.exp(-48 * u * u) - edge) / (1 - edge)
    starts = (np.arange(f0.size) * HOP / FS * fs + 0.5).astype(int) - length // 2
    voiced = np.flatnonzero((f0 > 0) & (starts >= 0) & (starts + length <= y.size))
    if voiced.size:
        windows = sliding_window_view(y, length)
        for begin in range(0, voiced.size, _BATCH):
            indices = voiced[begin:begin + _BATCH]
            roots = _burg_roots(windows[starts[indices]] * gaussian)
            frequency = np.angle(roots) * (fs / (2 * np.pi))
            allowed = (roots.imag > 0) & (frequency > 50) & (frequency < ceiling - 50)
            formants = np.sort(np.where(allowed, frequency, np.inf), axis=1)[:, :3]
            output[indices] = np.where(np.isfinite(formants), formants, 0.0)
    for column in range(3):
        output[:, column] = _smooth(output[:, column], output[:, column] > 0, 2, median=True)
    return output


def _warp_periods(
    x: Float32, pitches: Float32, frames: NDArray[np.intp], period: NDArray[np.intp], length: NDArray[np.intp],
) -> Float32:
    """Follow the interpolated frame pitch in both directions, then sample by Catmull-Rom."""
    max_length = int(np.max(length))
    middle = max_length // 2
    pos = np.tile(frames.astype(np.float64) * HOP, 2)
    here = np.tile(pitches[frames].astype(np.float64), 2)
    velocity = np.tile(FS / period, 2)
    velocity[frames.size:] *= -1.0
    padded_f0 = np.pad(pitches.astype(np.float64), (2, 2))
    left, right = padded_f0[:-1], padded_f0[1:]
    ratio = np.divide(left, right, out=np.zeros_like(left), where=right > 0)
    continuous = (ratio > 2**-0.25) & (ratio < 2**0.25)
    positions = np.empty((frames.size, max_length))
    positions[:, middle] = pos[:frames.size]
    for distance in range(1, max(middle, max_length - middle - 1) + 1):
        frame_pos = pos / HOP
        frame = np.floor(frame_pos).astype(np.intp)
        fraction = frame_pos - frame
        pair = np.clip(frame + 2, 0, continuous.size - 1)
        a, b = left[pair], right[pair]
        near = np.where(fraction < 0.5, np.where(a > 0, a, b), np.where(b > 0, b, a))
        small_jump = (near > here * 2**-0.4) & (near < here * 2**0.4)
        instant = np.where(continuous[pair], a + (b - a) * fraction, np.where(small_jump, near, here))
        pos += velocity / instant
        if middle + distance < max_length:
            positions[:, middle + distance] = pos[:frames.size]
        if distance <= middle:
            positions[:, middle - distance] = pos[frames.size:]

    indices = (middle - length // 2)[:, None] + np.arange(max_length)
    positions = np.take_along_axis(positions, np.minimum(max_length - 1, indices), axis=1)
    i = np.floor(positions).astype(np.intp)
    u = positions - i
    a, b, c, d = (x[np.clip(i + offset, 0, x.size - 1)].astype(np.float64) for offset in (-1, 0, 1, 2))
    cubic = b + 0.5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a)))
    edge = np.where((i >= 0) & (i < x.size), b, 0.0)
    return np.where((i >= 1) & (i + 2 < x.size), cubic, edge).astype(np.float32)


def _power(wave: Float32, lengths: NDArray[np.intp]) -> Float64:
    i = np.arange(wave.shape[1])
    hann = np.where(i < lengths[:, None], 0.5 - 0.5 * np.cos(2 * np.pi * (i + 0.5) / lengths[:, None]), 0.0)
    spectrum = fft.rfft(wave * hann, n=_FFT_SIZE)
    return (spectrum.real**2 + spectrum.imag**2) * (4.0 / lengths[:, None]**2)


def _peak_db(power: Float64, centers: Float64, width: float) -> Float64:
    start = np.maximum(1, np.floor((centers - width) / _BIN_HZ).astype(int))
    stop = np.minimum(_FFT_SIZE // 2 - 1, np.ceil((centers + width) / _BIN_HZ).astype(int))
    bins = start[:, None] + np.arange(np.max(stop - start) + 1)
    peaks = np.max(np.where(bins <= stop[:, None], power[:, np.minimum(bins, _FFT_SIZE // 2)], 0.0), axis=2)
    return 10 * np.log10(peaks + 1e-14)


def _noise_ratio(power: Float64, f0: float, fa: float, fb: float, length: int, fallback: float | Float32) -> Float64:
    b0, b1 = max(1, math.floor(fa / _BIN_HZ)), min(_FFT_SIZE // 2, math.ceil(fb / _BIN_HZ))
    band = np.sum(power[:, b0:b1 + 1], axis=1)
    prefix = np.pad(np.cumsum(power, axis=1), ((0, 0), (1, 0)))
    bins = np.arange(max(1, math.ceil(fa / f0)), math.floor(fb / f0) + 1) * f0 / _BIN_HZ
    if not bins.size:
        return np.broadcast_to(fallback, band.shape)
    width = 2.2 * _FFT_SIZE / length
    start = np.maximum(b0, np.ceil(bins - width).astype(int))
    stop = np.minimum(b1, np.floor(bins + width).astype(int))
    harmonic = np.sum(prefix[:, stop + 1] - prefix[:, start], axis=1)
    ratio = np.divide(
        np.maximum(band - harmonic, band * 1e-5), np.maximum(harmonic, band * 1e-5),
        out=np.ones_like(band), where=band > 0,
    )
    return np.where(band > 0, 10 * np.log10(ratio), fallback)


def _subharmonic(power: Float64, f0: float) -> Float64:
    last = min(_MAX_HARMONICS, math.floor(min(1800, FS / 2 - f0) / f0))
    orders = np.arange(1, last + 2)
    levels = _peak_db(power, orders * f0, 0.1 * f0)
    good = np.minimum(levels[:, :-1], levels[:, 1:]) >= levels.max(axis=1, keepdims=True) - 38
    middle = _peak_db(power, (orders[:-1] + 0.5) * f0, 0.06 * f0)
    quarters = np.maximum(
        _peak_db(power, (orders[:-1] + 0.27) * f0, 0.03 * f0),
        _peak_db(power, (orders[:-1] + 0.73) * f0, 0.03 * f0),
    )
    return np.sum(np.where(good, middle - quarters, 0.0), axis=1) / np.maximum(1, good.sum(axis=1))


def _resonance(frequency: Float64, center: Float64, bandwidth: float | Float64) -> Float64:
    half_squared = bandwidth**2 / 4
    return 10 * np.log10((center**2 + half_squared)**2 / (
        ((center - frequency)**2 + half_squared) * ((center + frequency)**2 + half_squared)
    ))


def _harmonic_measures(track: VoiceTrack, indices: NDArray[np.intp], db: Float32, ceiling: int) -> None:
    f0 = track.f0[indices, None].astype(np.float64)
    db = db.astype(np.float64)
    frequency = f0 * np.arange(1, db.shape[1] + 1)
    power = 10**(db / 10)
    ring = np.sum(np.where((frequency >= 2400) & (frequency <= 3800), power, 0.0), axis=1)
    all_power = np.sum(np.where(frequency < 5000, power, 0.0), axis=1)
    below = np.sum(np.where(frequency < 1000, power, 0.0), axis=1)
    above = np.sum(np.where((frequency >= 1000) & (frequency < 5000), power, 0.0), axis=1)
    valid = (all_power > 0) & (ring > 0)
    track.ringDb[indices[valid]] = 10 * np.log10(ring[valid] / all_power[valid])
    valid = (below > 0) & (above > 0)
    track.alphaRatio[indices[valid]] = 10 * np.log10(above[valid] / below[valid])
    top_low = np.max(np.where(frequency < 2000, db, -np.inf), axis=1)
    top_ring = np.max(np.where((frequency >= 2000) & (frequency < 4000), db, -np.inf), axis=1)
    valid = np.isfinite(top_low) & np.isfinite(top_ring)
    track.spr[indices[valid]] = top_ring[valid] - top_low[valid]

    formants = track.formants[indices].astype(np.float64)
    f1, f2, f3 = np.where(formants > 0, formants, [500, 1500, 2500]).T[:, :, None]
    tract = _resonance(frequency, f1, 60 + 0.04 * f1)
    tract += _resonance(frequency, f2, 90 + 0.02 * f2)
    tract += _resonance(frequency, f3, 150)
    for upper in range(1, 9):
        center = np.maximum(f3 + 600, 0.7 * ceiling) + (upper - 1) * ceiling / 5
        tract += _resonance(frequency, center, 200 + 50 * upper)
    residual = db - np.minimum(14, tract)
    weight = np.where(db > db.max(axis=1, keepdims=True) - 30, 1.0, 0.2)
    weight[frequency > 4000] = 0.0
    weight[f0[:, 0] * 5 < 4000, 0] = 0.0
    log_frequency = np.log2(frequency / 1000)
    w = weight.sum(axis=1)
    wx = (weight * log_frequency).sum(axis=1)
    wxx = (weight * log_frequency**2).sum(axis=1)
    wr = (weight * residual).sum(axis=1)
    wxr = (weight * residual * log_frequency).sum(axis=1)
    denominator = w * wxx - wx * wx
    slope = np.divide(w * wxr - wx * wr, denominator, out=np.full(w.shape, -9.0), where=denominator > 1e-9)
    track.slope[indices] = np.clip(slope, -30, 6)
    track.h1h2[indices] = residual[:, 0] - residual[:, 1]


def _measure_harmonics(x: Float32, track: VoiceTrack, ceiling: int) -> None:
    voiced = np.flatnonzero(track.f0 > 0)
    for begin in range(0, voiced.size, _BATCH):
        indices = voiced[begin:begin + _BATCH]
        period = np.maximum(8, (FS / track.f0[indices].astype(np.float64) + 0.5).astype(np.intp))
        periods = np.maximum(2, np.minimum(10, _FFT_SIZE // period))
        lengths = periods * period
        warped = _warp_periods(x, track.f0, indices, period, lengths)
        mid = np.minimum(5, periods)
        mids = (periods - mid) // 2 * period
        mid_lengths = mid * period
        windows = np.minimum(warped.shape[1] - 1, mids[:, None] + np.arange(mid_lengths.max()))
        short_power = _power(np.take_along_axis(warped, windows, axis=1), mid_lengths)
        long_power = _power(warped, lengths)
        for size in np.unique(period):
            rows = period == size
            frame = indices[rows]
            f0 = FS / int(size)
            count = min(_MAX_HARMONICS, math.floor(min(FS / 2 - 200, FS / 2 - f0) / f0))
            peaks = _peak_db(short_power[rows], np.arange(1, count + 1) * f0, 0.18 * f0).astype(np.float32)
            _harmonic_measures(track, frame, peaks, ceiling)
            spectrum = long_power[rows]
            split = (max(1, math.floor(1500 / f0)) + 0.5) * f0
            upper = (max(2, math.floor(5000 / f0)) + 0.5) * f0
            length = int(lengths[rows][0])
            track.nhrLow[frame] = _noise_ratio(spectrum, f0, 0.5 * f0, split, length, -30.0)
            track.nhrHigh[frame] = _noise_ratio(spectrum, f0, split, upper, length, track.nhrLow[frame])
            track.sub[frame] = _subharmonic(spectrum, f0)


def _name_vowels(track: VoiceTrack, female: int) -> None:
    sung = np.flatnonzero(track.sung)
    if not sung.size:
        return
    centers = _VOWEL_FEMALE if female else _VOWEL_MALE
    difference = (np.log(track.formants[sung, None, :2].astype(np.float64)) - np.log(centers)) * [1.6, 1.0]
    distance = np.hypot(difference[:, :, 0], difference[:, :, 1])
    nearest = np.argsort(distance, axis=1, kind="stable")[:, :2]
    first, second = np.take_along_axis(distance, nearest, axis=1).T
    raw = np.full(track.n, _NO_VOWEL, dtype=np.uint8)
    near = raw.copy()
    raw[sung] = nearest[:, 0]
    near[sung] = np.where(second - first < 0.1, nearest[:, 1], _NO_VOWEL)
    radius = 10
    for i in sung:
        count = [0] * len(VOWEL_NAMES)
        best = raw[i]
        for j in range(max(0, i - radius), min(track.n, i + radius + 1)):
            vowel = raw[j]
            if vowel != _NO_VOWEL:
                count[vowel] += radius + 1 - abs(j - i)
                if count[vowel] > count[best]:
                    best = vowel
        track.vowel[i] = best
        if raw[i] == best:
            track.vowelNear[i] = near[i]
        elif near[i] == best:
            track.vowelNear[i] = raw[i]
    edges = np.r_[0, np.flatnonzero(np.diff(track.vowel) != 0) + 1, track.n]
    for begin, end in zip(edges[:-1], edges[1:]):
        if track.vowel[begin] == _NO_VOWEL or end - begin >= 8:
            continue
        previous = track.vowel[begin - 1] if begin > 0 else _NO_VOWEL
        after = track.vowel[end] if end < track.n else _NO_VOWEL
        track.vowel[begin:end] = previous if previous != _NO_VOWEL else after if after != _NO_VOWEL else track.vowel[begin]


def _vibrato(track: VoiceTrack) -> None:
    voiced = track.f0 > 0
    track.note = _smooth(track.f0, voiced, 10, median=True)
    radius = 35
    if track.n < 2 * radius + 1:
        return
    cents = np.full(track.n, np.nan, dtype=np.float32)
    cents[voiced] = 1200 * np.log2(track.f0[voiced].astype(np.float64) / 440)
    flat = (cents - _smooth(cents.astype(np.float64), voiced, 12, median=False)).astype(np.float32)
    windows = sliding_window_view(flat, 2 * radius + 1)
    frames = np.flatnonzero(np.isfinite(windows).all(axis=1)) + radius
    if not frames.size:
        return
    windows = windows[frames - radius].astype(np.float64)
    low = math.floor(1 / 8 / track.hop + 0.5)
    high = math.floor(1 / 4.5 / track.hop + 0.5)
    correlation = np.zeros((frames.size, high - low + 3), dtype=np.float32)
    for col, lag in enumerate(range(low - 1, high + 2)):
        left, right = windows[:, :-lag], windows[:, lag:]
        num = np.einsum("ij,ij->i", left, right)
        e1 = np.einsum("ij,ij->i", left, left)
        e2 = np.einsum("ij,ij->i", right, right)
        correlation[:, col] = num / np.sqrt(e1 * e2 + 1e-9)
    best = np.argmax(correlation[:, 1:-1], axis=1) + 1
    row = np.arange(frames.size)
    y0, y1, y2 = (correlation[row, best + shift].astype(np.float64) for shift in (-1, 0, 1))
    denominator = y0 - 2 * y1 + y2
    delta = np.divide(0.5 * (y0 - y2), denominator, out=np.zeros_like(y1), where=denominator < 0)
    period = best + low - 1 + np.clip(delta, -0.5, 0.5)
    drift_gain = 1 - np.sinc(25.0 / period)
    pitch_gain = np.sinc(PITCH_WINDOW / (period * track.hop))
    extent = np.sqrt(2 * np.mean(windows**2, axis=1)) / drift_gain / pitch_gain
    good = (y1 >= 0.5) & (extent >= 15) & (extent <= 200)
    frames, period = frames[good], period[good]
    track.vibRate[frames] = 1.0 / (period * track.hop)
    track.vibExtent[frames] = extent[good]
    if frames.size:
        offsets = np.arange(1, math.ceil(period.max()) + 1)
        weights = np.clip(period[:, None] + 1.0 - offsets, 0.0, 1.0)
        both_sides = cents[frames[:, None] - offsets].astype(np.float64) + cents[frames[:, None] + offsets]
        mean = (cents[frames] + (weights * both_sides).sum(axis=1)) / (1 + 2 * weights.sum(axis=1))
        track.note[frames] = 440 * 2**(mean / 1200)


def _interpret(track: VoiceTrack) -> None:
    voiced = track.f0 > 0
    for name, model in SCALES.items():
        z = np.full(np.count_nonzero(voiced), model["intercept"])
        for feature, center, scale, coef in zip(model["features"], model["mean"], model["scale"], model["coef"]):
            z += coef * (getattr(track, feature)[voiced].astype(np.float64) - center) / scale
        reading = expit(z)
        if name == "breath":
            # Breath is adjusted with the unsmoothed grit reading below.
            raw_breath = reading
        else:
            getattr(track, name)[voiced] = reading
    track.breath[voiced] = raw_breath * (1.0 - 0.8 * track.grit[voiced].astype(np.float64))
    for name, radius in (("grit", 4), ("ring", 3), ("breath", 3), ("press", 2)):
        setattr(track, name, _smooth(getattr(track, name), voiced, radius, median=True))


def _classify_sound(x: Float32, track: VoiceTrack, floor: float, loud: float) -> None:
    voiced = track.f0 > 0
    levels = track.level.astype(np.float64)
    unpitched = np.flatnonzero(~voiced & (levels > floor))
    bins = np.arange(4, _FFT_SIZE // 2 + 1)
    for begin in range(0, unpitched.size, _BATCH):
        i = unpitched[begin:begin + _BATCH]
        length = 480
        requests = i[:, None] * HOP + np.arange(length) - length // 2
        window = np.where((requests >= 0) & (requests < x.size), x[np.clip(requests, 0, x.size - 1)], 0.0)
        power = _power(window, np.full(i.size, length))[:, 4:]
        energy = power.sum(axis=1)
        track.centroid[i] = np.divide(power @ (bins * _BIN_HZ), energy, out=np.zeros_like(energy), where=energy > 0)
    track.kind[voiced] = KIND["voiced"]
    noise = ~voiced & (levels > max(floor, loud - 45))
    track.kind[noise] = KIND["noise"]
    for start, end in _runs(noise):
        length = end - start
        centroid = np.mean(track.centroid[start:end], dtype=np.float64)
        level = np.mean(track.level[start:end], dtype=np.float64)
        if 15 <= length <= 120 and centroid < 3000 and level < loud - 14 and np.any(voiced[end:end + 30]):
            track.kind[start:end] = KIND["breath"]
        elif length >= 12 and centroid < 3200 and level > loud - 14:
            track.kind[start:end] = KIND["harsh"]


def analyze_audio(
    audio: str | Path | ArrayLike,
    fs: int | None = None,
    body_gender: str = "male",
    *,
    floor_db: float | None = None,
) -> VoiceTrack:
    """Analyze a file or mono array (at fs, default 16 kHz) using Chimera's acoustic pipeline."""
    if body_gender not in {"male", "female"}:
        raise ValueError("body_gender must be male or female")
    if isinstance(audio, (str, Path)):
        samples, fs = read_mono(audio)
    else:
        samples = np.asarray(audio)
        fs = FS if fs is None else fs
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("Expected a finite mono waveform")
    x = resample(samples, fs, FS)
    n = x.size // HOP

    def zeros() -> Float32:
        return np.zeros(n, dtype=np.float32)

    pitch = track_pitch(x)
    track = VoiceTrack(
        duration=x.size / FS, kind=np.zeros(n, dtype=np.uint8), level=np.full(n, -120, dtype=np.float32),
        f0=pitch.f0, note=zeros(), periodicity=pitch.periodicity, doubling=pitch.doubling,
        formants=np.zeros((n, 3), dtype=np.float32), sure=zeros(),
        vowel=np.full(n, _NO_VOWEL, dtype=np.uint8), vowelNear=np.full(n, _NO_VOWEL, dtype=np.uint8),
        slope=zeros(), h1h2=zeros(), alphaRatio=np.full(n, -30, dtype=np.float32),
        spr=np.full(n, -40, dtype=np.float32), ringDb=np.full(n, -60, dtype=np.float32),
        nhrLow=np.full(n, -30, dtype=np.float32), nhrHigh=np.full(n, -30, dtype=np.float32), sub=zeros(),
        centroid=zeros(), press=zeros(), ring=zeros(), breath=zeros(), grit=zeros(), vibRate=zeros(), vibExtent=zeros(),
    )
    if not n:
        return track
    centers = np.arange(n) * HOP
    a, b = np.maximum(0, centers - 240), np.minimum(x.size, centers + 240)
    squared = _energy_prefix(x)
    track.level[:] = 10 * np.log10((squared[b] - squared[a]) / (b - a) + 1e-12)
    loud_index = math.floor(n * 0.95)
    loud = float(np.partition(track.level, loud_index)[loud_index])
    floor = max(-72.0, loud - 50.0, -math.inf if floor_db is None else floor_db)
    track.f0[track.level.astype(np.float64) <= floor] = 0.0
    for start, end in _runs(track.f0 > 0):
        if end - start < 4:
            track.f0[start:end] = 0.0
    voiced = track.f0 > 0
    female = int(body_gender == "female")
    ceiling = 5000 + 500 * female
    track.formants = _track_formants(x, track.f0, ceiling)
    track.sure[voiced] = np.clip((700.0 - track.f0[voiced].astype(np.float64)) / 150.0, 0.0, 1.0)
    _measure_harmonics(x, track, ceiling)
    for name in ("slope", "h1h2", "nhrLow", "nhrHigh", "sub", "spr", "ringDb", "alphaRatio"):
        setattr(track, name, _smooth(getattr(track, name), voiced, 3, median=False))
    _name_vowels(track, female)
    _vibrato(track)
    _classify_sound(x, track, floor, loud)
    _interpret(track)
    return track


class FramePoint(TypedDict):
    t: float
    midi: float
    press: float
    ring: float
    breath: float
    grit: float


class GlissBreak(TypedDict):
    t: float
    midi: float
    note: str
    kind: str
    detail: str


def detect_gliss_breaks(frames: list[FramePoint]) -> list[GlissBreak]:
    """Chimera's break detector on the voiced 50 ms frame summaries."""
    if len(frames) < 6:
        return []
    merged: list[GlissBreak] = []
    last = len(frames) - 2 if len(frames) > 10 else len(frames)
    for i in range(1, last):
        prev, cur = frames[i - 1], frames[i]
        dt = cur["t"] - prev["t"]
        pitch_jump = abs(cur["midi"] - prev["midi"])
        time, midi = cur["t"], cur["midi"]
        if 0.08 <= dt <= 0.45 and pitch_jump >= 1.2:
            kind, detail = "gap", " 附近短时断声"
            time = (prev["t"] + cur["t"]) / 2
            midi = (prev["midi"] + cur["midi"]) / 2
        elif dt > 0.12:
            continue
        elif pitch_jump >= 2.2:
            kind, detail = "pitch", " 处音高跳变"
            midi = (prev["midi"] + cur["midi"]) / 2
        elif i >= 2 and time - frames[i - 2]["t"] <= 0.16:
            earlier = frames[i - 2]
            if abs(cur["press"] - earlier["press"]) >= 0.28:
                kind, detail = "drive", " 处推力断层"
            elif abs(cur["ring"] - earlier["ring"]) >= 0.28:
                kind, detail = "ring", " 处亮感断层"
            elif abs(cur["breath"] - earlier["breath"]) >= 0.30 and max(cur["breath"], earlier["breath"]) >= 0.42:
                kind, detail = "air", " 处突然漏气翻音"
            else:
                continue
        else:
            continue
        if not merged or time - merged[-1]["t"] >= 0.25:
            note = note_name_from_midi(midi) if math.isfinite(midi) and midi > 0 else "–"
            merged.append({"t": time, "midi": midi, "note": note, "kind": kind, "detail": note + detail})
            if len(merged) == 4:
                break
    return merged


def _median(values: np.ndarray) -> float:
    if not values.size:
        return 0.0
    mid = values.size // 2
    return float(np.partition(values, mid)[mid])


def summarize_track(track: VoiceTrack, i0: int = 0, i1: int | None = None) -> dict | None:
    """Summarize the sung frames in [i0, i1), with times relative to the first sung frame."""
    start = max(0, i0)
    stop = track.n if i1 is None else min(track.n, i1)
    if start >= stop:
        return None
    indices = np.flatnonzero(track.sung[start:stop]) + start
    n = indices.size
    if not n:
        return None
    f0 = track.f0[indices].astype(np.float64)
    note = track.note[indices].astype(np.float64)
    notes = np.sort(69 + 12 * np.log2(np.where(note > 0, note, f0) / 440))
    scales = {name: getattr(track, name)[indices] for name in ("press", "ring", "breath", "grit")}
    series = {**scales, "midi": 69 + 12 * np.log2(f0 / 440)}
    vibrato = indices[track.vibExtent[indices] > 0]
    streak = _runs(track.sung[start:stop] & (track.grit[start:stop].astype(np.float64) >= 0.58))
    vowels = Counter(track.vowelNames[v] for v in track.vowel[indices] if v != _NO_VOWEL)

    def stats(start: int, stop: int) -> dict[str, float]:
        return {key: _median(values[start:stop]) for key, values in series.items()}

    frames: list[FramePoint] = [
        {"t": float((indices[i] - indices[0]) * track.hop), **stats(i, i + 5)}
        for i in range(0, n, 5)
    ]
    mid = max(1, n // 2)
    return {
        "seconds": n * track.hop, **stats(0, n), "vowel": vowels.most_common(1)[0][0] if vowels else "",
        "low": float(notes[math.floor(n * 0.05)]), "high": float(notes[math.floor(n * 0.95)]),
        "vibShare": vibrato.size / n, "vibRate": _median(track.vibRate[vibrato]),
        "vibExtent": _median(track.vibExtent[vibrato]), "pressStd": float(np.std(scales["press"], dtype=np.float64)),
        "midiStd": float(np.std(series["midi"])),
        "maxGritStreak": float(np.max(streak[:, 1] - streak[:, 0], initial=0) * track.hop),
        "firstHalf": stats(0, mid), "secondHalf": stats(mid, n),
        "frames": frames, "breaks": detect_gliss_breaks(frames),
    }
