"""Window and seizure event metrics for grouped evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from eegseizure.evaluate import window_metrics


def _covered_seconds(starts: np.ndarray, window_s: float) -> float:
    """Measure the union of the observed window intervals."""
    if not len(starts):
        return 0.0
    ordered = np.sort(starts)
    return float(window_s + np.minimum(np.diff(ordered), window_s).sum())


def event_metrics(metadata: pd.DataFrame, predicted: np.ndarray, annotations: pd.DataFrame,
                  window_s: float, step_s: float) -> dict[str, float]:
    """Count detected seizures and false alarm runs using window completion times.

    A seizure is detected when a positive decision occurs inside its annotated
    interval. Adjacent positive decisions form one alarm. An alarm with no
    decision inside a seizure counts as a false alarm.
    """
    if len(metadata) != len(predicted) or window_s <= 0 or step_s <= 0:
        raise ValueError("Predictions must align with metadata and durations must be positive")
    events = annotations.dropna(subset=["seizure_start_s", "seizure_end_s"])
    intervals = {
        key: list(zip(group.seizure_start_s.astype(float), group.seizure_end_s.astype(float)))
        for key, group in events.groupby(["patient", "file"], sort=False)
    }
    windows = metadata[["patient", "file", "window_start_s"]].copy()
    windows["positive"] = np.asarray(predicted, dtype=bool)
    seizure_count = detected = false_alarms = 0
    seconds = 0.0
    latencies: list[float] = []
    for key, group in windows.groupby(["patient", "file"], sort=False):
        group = group.sort_values("window_start_s")
        starts = group.window_start_s.to_numpy(dtype=float)
        seconds += _covered_seconds(starts, window_s)
        decisions = starts[group.positive.to_numpy()] + window_s
        seizures = intervals.get(key, [])
        seizure_count += len(seizures)
        matched = np.zeros(len(decisions), dtype=bool)
        for start, end in seizures:
            inside = (decisions >= start) & (decisions < end)
            matched |= inside
            if inside.any():
                detected += 1
                latencies.append(float(decisions[inside][0] - start))
        if len(decisions):
            boundaries = np.r_[0, np.flatnonzero(np.diff(decisions) > step_s + 1e-6) + 1, len(decisions)]
            false_alarms += sum(not matched[left:right].any()
                                for left, right in zip(boundaries[:-1], boundaries[1:]))
    hours = seconds / 3600.0
    return {
        "seizures": float(seizure_count),
        "detected_seizures": float(detected),
        "seizure_sensitivity": detected / seizure_count if seizure_count else float("nan"),
        "false_alarms": float(false_alarms),
        "monitor_hours": hours,
        "false_alarms_per_hour": false_alarms / hours if hours else float("nan"),
        "latency_mean_s": float(np.mean(latencies)) if latencies else float("nan"),
        "latency_median_s": float(np.median(latencies)) if latencies else float("nan"),
    }


def prediction_metrics(metadata: pd.DataFrame, predicted: np.ndarray, scores: np.ndarray,
                       annotations: pd.DataFrame, window_s: float,
                       step_s: float) -> dict[str, float]:
    """Combine window classification metrics with event metrics."""
    return {
        **window_metrics(metadata.label.to_numpy(), predicted, scores),
        **event_metrics(metadata, predicted, annotations, window_s, step_s),
    }
