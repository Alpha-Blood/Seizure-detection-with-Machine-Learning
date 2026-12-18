"""Tests for spectral and time-domain features on synthetic signals."""

import numpy as np

from eegseizure.features import extract_features


def test_sine_maps_to_expected_band() -> None:
    """A pure 10 Hz sine has dominant alpha power."""
    fs = 250.0
    time = np.arange(int(4 * fs)) / fs
    result = extract_features(np.sin(2 * np.pi * 10 * time), fs)
    assert result["alpha_relative_power"] > 0.95
    assert result["alpha_power"] > result["delta_power"]


def test_flat_and_noisy_windows_are_finite() -> None:
    """Degenerate and random signals produce no NaN or infinite features."""
    rng = np.random.default_rng(7)
    for signal in (np.zeros(1000), rng.normal(size=1000)):
        values = np.asarray(list(extract_features(signal, 250).values()))
        assert np.isfinite(values).all()
    assert extract_features(np.zeros(1000), 250)["hjorth_mobility"] == 0
