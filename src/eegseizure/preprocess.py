"""Pure NumPy EEG resampling and filtering operations."""

from fractions import Fraction

import numpy as np
from scipy.signal import butter, iirnotch, resample_poly, sosfilt, sosfiltfilt, tf2sos


def resample_to(x: np.ndarray, fs: float, target_fs: float) -> np.ndarray:
    """Polyphase-resample a signal from ``fs`` to ``target_fs`` Hz."""
    if fs <= 0 or target_fs <= 0:
        raise ValueError("Sampling rates must be positive")
    ratio = Fraction(str(target_fs / fs)).limit_denominator(100_000)
    return resample_poly(np.asarray(x, dtype=np.float64), ratio.numerator, ratio.denominator)


def bandpass_filter(x: np.ndarray, fs: float, low_hz: float, high_hz: float,
                    order: int = 4, causal: bool = False) -> np.ndarray:
    """Apply Butterworth bandpass with causal or zero-phase filtering."""
    if not 0 < low_hz < high_hz < fs / 2:
        raise ValueError("Band edges must satisfy 0 < low < high < Nyquist")
    sos = butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    values = np.asarray(x, dtype=np.float64)
    return sosfilt(sos, values) if causal else sosfiltfilt(sos, values)


def notch_filter(x: np.ndarray, fs: float, notch_hz: float, quality_factor: float,
                 causal: bool = False) -> np.ndarray:
    """Apply a notch filter using causal or zero-phase filtering."""
    if not 0 < notch_hz < fs / 2 or quality_factor <= 0:
        raise ValueError("Notch frequency must be below Nyquist and Q must be positive")
    b, a = iirnotch(notch_hz, quality_factor, fs=fs)
    sos = tf2sos(b, a)
    values = np.asarray(x, dtype=np.float64)
    return sosfilt(sos, values) if causal else sosfiltfilt(sos, values)
