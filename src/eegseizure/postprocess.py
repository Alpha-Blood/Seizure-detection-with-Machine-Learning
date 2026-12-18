"""Causal score processing and alarm-event evaluation for Phase 6."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def _boundaries(metadata: pd.DataFrame, step_s: float) -> np.ndarray:
    """Mark recording starts and gaps in sorted window metadata."""
    if metadata.empty:
        return np.empty(0, dtype=bool)
    patient = metadata.patient.to_numpy()
    file = metadata.file.to_numpy()
    start = metadata.window_start_s.to_numpy(dtype=float)
    return np.r_[True, (patient[1:] != patient[:-1]) | (file[1:] != file[:-1]) |
                 (np.abs(np.diff(start) - step_s) > 1e-6)]


def moving_average(scores: np.ndarray, resets: np.ndarray, n: int) -> np.ndarray:
    """Average up to n current and past scores, resetting at recording gaps."""
    values = np.asarray(scores, dtype=float)
    if n < 1 or len(values) != len(resets):
        raise ValueError("Positive n and aligned resets are required")
    if not len(values):
        return values.copy()
    indices = np.arange(len(values))
    first = np.maximum.accumulate(np.where(resets, indices, 0))
    left = np.maximum(first, indices - n + 1)
    cumulative = np.r_[0.0, np.cumsum(values)]
    return (cumulative[indices + 1] - cumulative[left]) / (indices + 1 - left)


def k_of_n(scores: np.ndarray, resets: np.ndarray, threshold: float, k: int, n: int) -> np.ndarray:
    """Require k threshold crossings among the last n available decisions."""
    if not 1 <= k <= n:
        raise ValueError("Require 1 <= k <= n")
    votes = moving_average((np.asarray(scores) >= threshold).astype(float), resets, n)
    indices = np.arange(len(votes))
    first = np.maximum.accumulate(np.where(resets, indices, 0)) if len(votes) else indices
    counts = np.minimum(n, indices - first + 1)
    return np.rint(votes * counts) >= k


def hysteresis(scores: np.ndarray, resets: np.ndarray, on: float, off: float) -> np.ndarray:
    """Keep an alarm active until the score falls below the off threshold."""
    if off > on or len(scores) != len(resets):
        raise ValueError("Off threshold must not exceed on threshold")
    values = np.asarray(scores)
    switches = (values >= on) | (values < off) | resets
    positions = np.flatnonzero(switches)
    state = values[positions] >= on
    state[resets[positions] & (values[positions] < on)] = False
    indices = np.searchsorted(positions, np.arange(len(values)), side="right") - 1
    return np.where(indices >= 0, state[np.maximum(indices, 0)], False) if len(positions) else np.zeros(len(values), bool)


def decisions(scores: np.ndarray, resets: np.ndarray, threshold: float,
              method: str, n: int = 1, k: int = 1, off_ratio: float = 0.8,
              excluded: np.ndarray | None = None) -> np.ndarray:
    """Apply a causal processing rule and optionally suppress low-quality windows."""
    if method == "average":
        result = moving_average(scores, resets, n) >= threshold
    elif method == "k_of_n":
        result = k_of_n(scores, resets, threshold, k, n)
    elif method == "hysteresis":
        result = hysteresis(scores, resets, threshold, threshold * off_ratio)
    else:
        raise ValueError(f"Unknown processing method {method}")
    if excluded is not None:
        result &= ~np.asarray(excluded, dtype=bool)
    return result


def _interval_union_length(intervals: list[tuple[float, float]]) -> float:
    """Return the length of the union of finite intervals."""
    total = 0.0
    end = -np.inf
    for left, right in sorted(intervals):
        if right > max(left, end):
            total += right - max(left, end)
        end = max(end, right)
    return total


@dataclass
class AlarmTimeline:
    """Precomputed chronological coordinates and annotated event intervals."""

    resets: np.ndarray
    times: np.ndarray
    seizures: list[tuple[float, float]]
    nonseizure_hours: float

    @classmethod
    def build(cls, metadata: pd.DataFrame, annotations: pd.DataFrame, window_s: float,
              step_s: float, early_s: float, refractory_s: float) -> AlarmTimeline:
        """Build from metadata sorted by patient, file and window start."""
        resets = _boundaries(metadata, step_s)
        times = np.empty(len(metadata), dtype=float)
        seizures: list[tuple[float, float]] = []
        nonseizure = 0.0
        lookup = {(str(p), str(f)): list(zip(g.seizure_start_s, g.seizure_end_s))
                  for (p, f), g in annotations.dropna(subset=["seizure_start_s", "seizure_end_s"])
                  .groupby(["patient", "file"], sort=False)}
        offset = 0.0
        for (patient, file), positions in metadata.groupby(["patient", "file"], sort=False).indices.items():
            starts = metadata.iloc[positions].window_start_s.to_numpy(dtype=float)
            if np.any(np.diff(starts) < 0):
                raise ValueError("Metadata must be chronologically sorted within recordings")
            intervals = [(float(a), float(b)) for a, b in lookup.get((str(patient), str(file)), [])]
            observed = [(float(t), float(t + window_s)) for t in starts]
            # Merge observation coverage before intersecting it with seizure intervals.
            coverage: list[tuple[float, float]] = []
            for a, b in observed:
                if coverage and a <= coverage[-1][1] + 1e-6:
                    coverage[-1] = (coverage[-1][0], max(b, coverage[-1][1]))
                else:
                    coverage.append((a, b))
            overlap = [(max(a, c), min(b, d)) for a, b in coverage for c, d in intervals
                       if min(b, d) > max(a, c)]
            nonseizure += _interval_union_length(coverage) - _interval_union_length(overlap)
            times[positions] = starts + window_s + offset
            seizures.extend((a + offset - early_s, b + offset) for a, b in intervals)
            offset += max(float(starts[-1] + window_s), max((b for _, b in intervals), default=0.0)) + refractory_s + early_s + 1
        if np.any(np.diff(times) < 0):
            raise ValueError("Metadata must be grouped by patient and file")
        return cls(resets, times, sorted(seizures), nonseizure / 3600, early_s)

    def alarm_indices(self, positive: np.ndarray, refractory_s: float) -> np.ndarray:
        """Merge consecutive positives and suppress starts inside the refractory period."""
        positive = np.asarray(positive, dtype=bool)
        if len(positive) != len(self.times) or refractory_s < 0:
            raise ValueError("Aligned decisions and nonnegative refractory time are required")
        previous = np.r_[False, positive[:-1]] if len(positive) else positive
        candidates = np.flatnonzero(positive & (~previous | self.resets))
        candidate_times = self.times[candidates]
        accepted: list[int] = []
        index = 0
        while index < len(candidates):
            current = candidates[index]
            accepted.append(int(current))
            index = max(index + 1, int(np.searchsorted(candidate_times, self.times[current] + refractory_s,
                                                       side="left")))
        return np.asarray(accepted, dtype=int)

    def metrics(self, positive: np.ndarray, refractory_s: float) -> dict[str, float]:
        """Match alarm starts to early-onset through offset intervals."""
        alarms = self.times[self.alarm_indices(positive, refractory_s)]
        matched = np.zeros(len(alarms), dtype=bool)
        latencies = []
        for left, right in self.seizures:
            lo = np.searchsorted(alarms, left, side="left")
            hi = np.searchsorted(alarms, right, side="right")
            if hi > lo:
                matched[lo:hi] = True
                # The onset is recovered from the configured early interval by the caller.
                latencies.append(float(alarms[lo] - left))
        false = int(np.count_nonzero(~matched))
        return {"seizures": float(len(self.seizures)), "detected": float(len(latencies)),
                "sensitivity": len(latencies) / len(self.seizures) if self.seizures else float("nan"),
                "false_alarms": float(false), "nonseizure_hours": self.nonseizure_hours,
                "false_alarms_per_hour": false / self.nonseizure_hours if self.nonseizure_hours else float("nan"),
                "latency_mean_s": float(np.mean(latencies)) - self.early_s if latencies else float("nan"),
                "latency_median_s": float(np.median(latencies)) - self.early_s if latencies else float("nan")}

    early_s: float = 0.0
