"""Synthetic tests for causal context, quality and alarm operating points."""

import numpy as np
import pandas as pd
import pytest

from eegseizure.phase6 import choose_threshold, processing_grid
from eegseizure.phase6 import _aggregate, _crossfit_scores
from eegseizure.phase6_data import causal_resample, context_features, quality_flags
from eegseizure.phase6_resweep import validate_resweep_config
from eegseizure.phase6_inspect import alarm_locations
from eegseizure.postprocess import AlarmTimeline, _boundaries, decisions, hysteresis, k_of_n, moving_average


def metadata(starts: list[int]) -> pd.DataFrame:
    """Create one synthetic recording's window metadata."""
    return pd.DataFrame({"patient": "p", "file": "f", "window_start_s": starts})


def test_processing_is_causal_and_resets() -> None:
    """Future scores and previous recordings cannot change current decisions."""
    resets = np.array([True, False, False, True, False])
    scores = np.array([0.9, 0.6, 0.2, 0.3, 0.8])
    np.testing.assert_allclose(moving_average(scores, resets, 2), [0.9, 0.75, 0.4, 0.3, 0.55])
    np.testing.assert_array_equal(k_of_n(scores, resets, 0.5, 2, 2), [False, True, False, False, False])
    np.testing.assert_array_equal(hysteresis(scores, resets, 0.8, 0.5), [True, True, False, False, True])
    np.testing.assert_array_equal(decisions(scores, resets, 0.5, "average", excluded=~resets),
                                  [True, False, False, False, False])
    with pytest.raises(ValueError):
        k_of_n(scores, resets, 0.5, 3, 2)


def test_event_refractory_latency_and_nonseizure_time() -> None:
    """Alarm starts, early detections and refractory suppression use elapsed time."""
    meta = metadata([0, 2, 4, 6, 8, 10, 12, 14, 16, 18])
    annotations = pd.DataFrame({"patient": ["p"], "file": ["f"],
                                "seizure_start_s": [12], "seizure_end_s": [16]})
    timeline = AlarmTimeline.build(meta, annotations, 4, 2, 2, 6)
    positive = np.array([1, 1, 0, 1, 0, 1, 0, 0, 1, 0], dtype=bool)
    np.testing.assert_array_equal(timeline.alarm_indices(positive, 6), [0, 3, 8])
    np.testing.assert_array_equal(alarm_locations(timeline, positive.astype(float), 0.5, 6), [0, 3, 8])
    result = timeline.metrics(positive, 6)
    assert result["detected"] == 1
    assert result["latency_mean_s"] == -2
    assert result["false_alarms"] == 2
    assert np.isclose(result["nonseizure_hours"], 18 / 3600)


def test_context_excludes_current_and_resets_at_gaps() -> None:
    """Lag and rolling features use only earlier windows of the same recording."""
    frame = metadata([0, 2, 4, 10, 12]).assign(value=[1, 3, 9, 50, 60])
    result = context_features(frame, ["value"], 2, [1, 2], [4])
    np.testing.assert_allclose(result.value_lag1, [0, 1, 3, 0, 50])
    np.testing.assert_allclose(result.value_lag2, [0, 0, 1, 0, 0])
    np.testing.assert_allclose(result.value_mean4s, [0, 1, 2, 0, 50])
    np.testing.assert_allclose(result.value_std4s, [0, 0, 1, 0, 0])
    assert _boundaries(frame, 2).tolist() == [True, False, False, True, False]


def test_quality_and_resampling_are_causal() -> None:
    """Quality flags identify synthetic artefacts and FIR output uses no future samples."""
    fs = 250
    t = np.arange(1000) / fs
    config = {"flat_std_uv": 0.5, "amplitude_uv": 250, "mains_ratio": 0.2,
              "mains_band_hz": [48, 52]}
    flags = quality_flags(np.array([np.zeros_like(t), 300 * np.sin(2 * np.pi * 10 * t),
                                    10 * np.sin(2 * np.pi * 50 * t)]), fs, config)
    assert flags.quality_flat.tolist() == [1, 0, 0]
    assert flags.quality_amplitude.tolist() == [0, 1, 0]
    assert flags.quality_mains.tolist() == [0, 0, 1]
    x = np.arange(256, dtype=float)
    full = causal_resample(x, 256, 250, 10, 5)
    prefix = causal_resample(x[:128], 256, 250, 10, 5)
    np.testing.assert_allclose(full[:len(prefix)], prefix)
    assert len(full) == 250


def test_threshold_selection_and_grid() -> None:
    """Selection uses feasible training points and favors lower false-alarm rates."""
    curve = [{"threshold": 0.3, "sensitivity": 0.9, "false_alarms_per_hour": 6},
             {"threshold": 0.6, "sensitivity": 0.8, "false_alarms_per_hour": 2},
             {"threshold": 0.8, "sensitivity": 0.8, "false_alarms_per_hour": 1}]
    assert choose_threshold(curve, 5) == 0.8
    with pytest.raises(ValueError):
        choose_threshold(curve, 0)
    assert len(processing_grid({"moving_average_windows": [1, 2, 3, 5], "k_of_n": [[2, 3]]})) == 6


def test_crossfit_uses_disjoint_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    """Calibration scores never come from a fit containing their recording group."""
    import eegseizure.phase6 as module

    seen = []
    def fit(model: str, params: dict, x: np.ndarray, y: np.ndarray, config: dict) -> set:
        """Record the groups supplied to each synthetic fit."""
        groups = set(x[:, 0])
        seen.append(groups)
        return groups

    def score(estimator: set, x: np.ndarray, model: str) -> np.ndarray:
        """Assert that every scored group is absent from the fit."""
        assert not estimator.intersection(x[:, 0])
        return np.full(len(x), 0.5)

    monkeypatch.setattr(module, "_fit_model", fit)
    monkeypatch.setattr(module, "_scores", score)
    groups = np.repeat(np.arange(5), 4)
    x = groups[:, None].astype(float)
    y = np.tile([0, 1, 0, 1], 5)
    train, test = _crossfit_scores("synthetic", x, y, groups,
                                   {"phase6": {"calibration_folds": 2}, "random_state": 42},
                                   np.arange(16), np.arange(16, 20))
    assert len(seen) == 3
    np.testing.assert_array_equal(train, np.full(16, 0.5))
    np.testing.assert_array_equal(test, np.full(4, 0.5))


def test_aggregation_weights_by_events_and_hours() -> None:
    """Pooled rates and latency use counts and exposure."""
    frame = pd.DataFrame({"group": ["x", "x"], "seizures": [2, 3], "detected": [1, 3],
                          "false_alarms": [2, 4], "nonseizure_hours": [1, 2],
                          "latency_mean_s": [2, 6]})
    result = _aggregate(frame, ["group"]).iloc[0]
    assert result.sensitivity == 0.8
    assert result.false_alarms_per_hour == 2
    assert result.latency_mean_s == 5


def test_resweep_only_allows_threshold_changes() -> None:
    """Cached scores cannot be reused after model or preprocessing changes."""
    original = {"phase6": {"thresholds": [0.5]}, "seed": 42}
    validate_resweep_config(original, {"phase6": {"thresholds": [0.3, 0.5]}, "seed": 42})
    with pytest.raises(ValueError):
        validate_resweep_config(original, {"phase6": {"thresholds": [0.5]}, "seed": 43})
