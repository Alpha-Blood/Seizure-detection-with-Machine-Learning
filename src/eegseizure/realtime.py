"""Stateful causal EEG processing and alarm simulation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Iterator

import numpy as np
from scipy.signal import butter, firwin, iirnotch, sosfilt, tf2sos, upfirdn


class CausalResampler:
    """Resample arbitrary chunks with the same delayed FIR as Phase 6."""

    def __init__(self, fs: float, target_fs: float, half_length_factor: int, beta: float):
        if fs <= 0 or target_fs <= 0 or half_length_factor < 1:
            raise ValueError("Positive rates and FIR length are required")
        ratio = (Fraction(str(target_fs)) / Fraction(str(fs))).limit_denominator(100_000)
        self.up, self.down = ratio.numerator, ratio.denominator
        rate = max(self.up, self.down)
        self.taps = (firwin(2 * half_length_factor * rate + 1, 1 / rate,
                            window=("kaiser", beta)) * self.up) if rate > 1 else np.ones(1)
        self.buffer = np.empty(0)
        self.base = self.received = self.emitted = 0

    def process(self, chunk: np.ndarray) -> np.ndarray:
        """Return all output samples determined by the input received so far."""
        values = np.asarray(chunk, dtype=float)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError("Input must be a finite one-dimensional signal")
        if not len(values):
            return np.empty(0)
        self.buffer = np.concatenate([self.buffer, values])
        self.received += len(values)
        end = (self.received * self.up + self.down - 1) // self.down
        local = upfirdn(self.taps, self.buffer, up=self.up, down=self.down)
        origin = self.base * self.up // self.down
        result = local[self.emitted - origin:end - origin].copy()
        self.emitted = end
        # Align the retained input origin to a whole output polyphase period.
        earliest = max(0, (self.emitted * self.down - (len(self.taps) - 1)) // self.up)
        new_base = (earliest // self.down) * self.down
        self.buffer = self.buffer[new_base - self.base:]
        self.base = new_base
        return result


class CausalFilter:
    """Carry Butterworth and notch filter state across chunks."""

    def __init__(self, fs: float, band: list[float], order: int, notch: float, quality: float):
        low, high = band
        if not 0 < low < high < fs / 2 or not 0 < notch < fs / 2 or quality <= 0:
            raise ValueError("Invalid filter frequencies or quality factor")
        band_sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
        b, a = iirnotch(notch, quality, fs=fs)
        self.sos = np.vstack([band_sos, tf2sos(b, a)])
        self.state = np.zeros((len(self.sos), 2))

    def process(self, chunk: np.ndarray) -> np.ndarray:
        """Filter a chunk with zero initial state and persistent filter history."""
        if not len(chunk):
            return np.empty(0)
        result, self.state = sosfilt(self.sos, chunk, zi=self.state)
        return result


class VotingAlarm:
    """Causal k-of-n voting, merged positive runs and refractory suppression."""

    def __init__(self, threshold: float, k: int, n: int, refractory_s: float):
        if not 1 <= k <= n or refractory_s < 0:
            raise ValueError("Require 1 <= k <= n and nonnegative refractory time")
        self.threshold, self.k, self.refractory = threshold, k, refractory_s
        self.votes: deque[bool] = deque(maxlen=n)
        self.active = False
        self.last_alarm = -np.inf

    def update(self, score: float, time_s: float) -> tuple[bool, bool]:
        """Return the current vote state and whether a new alarm starts."""
        self.votes.append(score >= self.threshold)
        active = sum(self.votes) >= self.k
        alarm = active and not self.active and time_s - self.last_alarm >= self.refractory
        if alarm:
            self.last_alarm = time_s
        self.active = active
        return active, alarm


@dataclass(frozen=True)
class Decision:
    """One window's score and alarm state, timestamped at window completion."""

    start_s: float
    decision_s: float
    score: float
    positive: bool
    alarm: bool


class StreamingDetector:
    """Process a single uninterrupted recording without future samples."""

    def __init__(self, source_fs: float, config: dict, scorer: Callable[[np.ndarray, float], float],
                 threshold: float):
        fs = float(config["target_fs"])
        p6, p7 = config["phase6"], config["phase7"]
        self.fs = fs
        self.resampler = CausalResampler(source_fs, fs, int(p6["resample_half_length_factor"]),
                                         float(p6["resample_kaiser_beta"]))
        self.filter = CausalFilter(fs, config["bandpass"], int(config["filter_order"]),
                                   float(config["notch"]), float(config["notch_quality_factor"]))
        self.size = round(fs * float(config["window_s"]))
        self.step = round(fs * float(config["step_s"]))
        if not 0 < self.step <= self.size:
            raise ValueError("Streaming step must be positive and at most the window size")
        self.alarm = VotingAlarm(threshold, int(p7["voting_k"]), int(p7["voting_n"]),
                                 float(p6["refractory_s"]))
        self.scorer = scorer
        self.buffer = np.empty(0)
        self.start = 0

    def process(self, chunk: np.ndarray) -> list[Decision]:
        """Consume a source-rate chunk and emit completed windows in order."""
        values = self.filter.process(self.resampler.process(chunk))
        self.buffer = np.concatenate([self.buffer, values])
        results = []
        consumed = 0
        while len(self.buffer) - consumed >= self.size:
            window = self.buffer[consumed:consumed + self.size]
            start_s = self.start / self.fs
            end_s = (self.start + self.size) / self.fs
            score = float(self.scorer(window, self.fs))
            if not np.isfinite(score):
                raise ValueError("Scorer returned a non-finite value")
            positive, alarm = self.alarm.update(score, end_s)
            results.append(Decision(start_s, end_s, score, positive, alarm))
            consumed += self.step
            self.start += self.step
        self.buffer = self.buffer[consumed:].copy()
        return results


def chunks(x: np.ndarray, fs: float, seconds: float) -> Iterator[np.ndarray]:
    """Yield source-rate chunks, including the final partial chunk."""
    size = round(fs * seconds)
    if size < 1:
        raise ValueError("Chunk duration must be positive")
    for start in range(0, len(x), size):
        yield x[start:start + size]
