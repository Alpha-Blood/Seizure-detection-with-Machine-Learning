"""Tests for fixed windows and overlap labels."""

import numpy as np

from eegseizure.windowing import label_windows, make_windows


def test_window_count_shape_and_starts() -> None:
    """Four-second windows with a two-second hop have expected geometry."""
    signal = np.arange(10 * 10)
    windows = make_windows(signal, 10, 4, 2)
    assert windows.shape == (4, 40)
    assert windows[1, 0] == 20
    labels, starts = label_windows(4, 10, 4, 2, [(2, 4)], 0.5)
    assert starts.tolist() == [0, 2, 4, 6]
    assert labels.tolist() == [0, 0, 0, 0]


def test_overlap_strict_threshold_spanning_and_end() -> None:
    """Only overlap strictly greater than threshold counts, including file end."""
    labels, _ = label_windows(4, 1, 4, 2, [(1, 4), (4, 7), (7, 10)], 0.5)
    assert labels.tolist() == [1, 0, 1, 1]


def test_seizure_inside_one_window_and_exact_threshold() -> None:
    """A seizure in one window labels it if overlap exceeds half the window."""
    labels, _ = label_windows(3, 1, 4, 2, [(0.5, 3), (4, 6)], 0.5)
    assert labels.tolist() == [1, 0, 0]
