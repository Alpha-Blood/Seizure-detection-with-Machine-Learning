"""Tests for preprocessing with deterministic synthetic signals."""

import numpy as np

from eegseizure.preprocess import bandpass_filter, notch_filter, resample_to


def test_resample_256_to_250_length() -> None:
    """Resampling preserves duration within one output sample."""
    signal = np.zeros(2560)
    result = resample_to(signal, 256, 250)
    assert abs(len(result) - 2500) <= 1


def test_notch_attenuates_mains_and_passes_ten_hz() -> None:
    """A 50 Hz sinusoid is removed while a 10 Hz sinusoid remains."""
    fs = 250.0
    time = np.arange(int(10 * fs)) / fs
    mains = np.sin(2 * np.pi * 50 * time)
    alpha = np.sin(2 * np.pi * 10 * time)
    assert np.std(notch_filter(mains, fs, 50, 30)) < 0.15 * np.std(mains)
    assert np.std(notch_filter(alpha, fs, 50, 30)) > 0.9 * np.std(alpha)


def test_bandpass_passes_ten_hz_and_rejects_fifty_hz() -> None:
    """The configured passband retains 10 Hz and rejects 50 Hz."""
    fs = 250.0
    time = np.arange(int(10 * fs)) / fs
    signal = np.sin(2 * np.pi * 10 * time) + np.sin(2 * np.pi * 50 * time)
    result = bandpass_filter(signal, fs, 0.5, 40)
    assert np.std(result) < 0.9 * np.std(signal)
    assert np.std(result) > 0.6
