"""Fixed-length EEG window creation and seizure labeling."""

import numpy as np


def _window_geometry(fs: float, window_s: float, step_s: float) -> tuple[int, int]:
    """Return integer sample counts for a validated window geometry."""
    if fs <= 0 or window_s <= 0 or step_s <= 0:
        raise ValueError("Sampling rate and window durations must be positive")
    window = round(fs * window_s)
    step = round(fs * step_s)
    if not np.isclose(window, fs * window_s) or not np.isclose(step, fs * step_s):
        raise ValueError("Window and step durations must resolve to integer sample counts")
    return window, step


def make_windows(x: np.ndarray, fs: float, window_s: float, step_s: float) -> np.ndarray:
    """Split a one-dimensional signal into full, overlapping windows."""
    signal = np.asarray(x)
    if signal.ndim != 1:
        raise ValueError("Signal must be one-dimensional")
    window, step = _window_geometry(fs, window_s, step_s)
    count = max(0, (len(signal) - window) // step + 1)
    if count == 0:
        return np.empty((0, window), dtype=signal.dtype)
    starts = np.arange(count) * step
    return np.stack([signal[start:start + window] for start in starts])


def label_windows(n_windows: int, fs: float, window_s: float, step_s: float,
                  seizure_intervals: list[tuple[float, float]], threshold: float
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Label full windows by seizure overlap and return labels and start times."""
    if n_windows < 0 or not 0 <= threshold <= 1:
        raise ValueError("n_windows must be nonnegative and threshold must be in [0, 1]")
    _window_geometry(fs, window_s, step_s)
    starts = np.arange(n_windows, dtype=np.float64) * step_s
    labels = np.zeros(n_windows, dtype=np.uint8)
    for index, start in enumerate(starts):
        end = start + window_s
        overlap = max((max(0.0, min(end, seizure_end) - max(start, seizure_start))
                       for seizure_start, seizure_end in seizure_intervals), default=0.0)
        labels[index] = overlap > threshold * window_s
    return labels, starts
