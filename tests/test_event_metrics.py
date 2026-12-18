"""Synthetic tests for event matching and monitoring time."""

import numpy as np
import pandas as pd

from eegseizure.event_metrics import event_metrics


def test_event_detection_and_false_alarm_runs() -> None:
    """A contiguous false run counts once and latency uses decision time."""
    windows = pd.DataFrame({
        "patient": ["a"] * 6, "file": ["a.edf"] * 6,
        "window_start_s": [0, 2, 4, 6, 8, 10],
    })
    annotations = pd.DataFrame({
        "patient": ["a"], "file": ["a.edf"],
        "seizure_start_s": [8.0], "seizure_end_s": [12.0],
    })
    result = event_metrics(windows, np.array([1, 1, 0, 1, 0, 1]), annotations, 4, 2)
    assert result["seizures"] == 1
    assert result["detected_seizures"] == 1
    assert result["latency_mean_s"] == 2
    assert result["false_alarms"] == 2
    assert np.isclose(result["monitor_hours"], 14 / 3600)


def test_no_detection_has_undefined_latency() -> None:
    """Missed seizures have no measured detection latency."""
    windows = pd.DataFrame({"patient": ["a"], "file": ["a.edf"], "window_start_s": [0]})
    annotations = pd.DataFrame({"patient": ["a"], "file": ["a.edf"],
                                "seizure_start_s": [1], "seizure_end_s": [5]})
    result = event_metrics(windows, np.array([0]), annotations, 4, 2)
    assert result["seizure_sensitivity"] == 0
    assert np.isnan(result["latency_mean_s"])
