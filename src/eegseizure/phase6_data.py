"""Causal signal features, quality flags and past-only temporal context."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import firwin, upfirdn, welch
from tqdm import tqdm

from eegseizure.config import load_config
from eegseizure.data.loader import load_channel
from eegseizure.features import extract_features_batch
from eegseizure.postprocess import _boundaries
from eegseizure.preprocess import bandpass_filter, notch_filter
from eegseizure.windowing import label_windows

META = ["patient", "file", "window_start_s", "label", "fs"]
QUALITY = ["quality_flat", "quality_amplitude", "quality_mains"]


def causal_resample(x: np.ndarray, fs: float, target_fs: float,
                    half_length_factor: int, beta: float) -> np.ndarray:
    """Use a one-sided polyphase FIR, retaining its startup delay."""
    if fs <= 0 or target_fs <= 0 or half_length_factor < 1:
        raise ValueError("Rates and FIR length factor must be positive")
    values = np.asarray(x, dtype=float)
    if fs == target_fs:
        return values.copy()
    ratio = (Fraction(str(target_fs)) / Fraction(str(fs))).limit_denominator(100_000)
    up, down = ratio.numerator, ratio.denominator
    rate = max(up, down)
    taps = firwin(2 * half_length_factor * rate + 1, 1 / rate, window=("kaiser", beta)) * up
    length = (len(values) * up + down - 1) // down
    return upfirdn(taps, values, up=up, down=down)[:length]


def quality_flags(windows: np.ndarray, fs: float, config: dict) -> pd.DataFrame:
    """Flag flat, high-amplitude and mains-contaminated pre-filter windows."""
    values = np.asarray(windows, dtype=float)
    if values.ndim != 2 or values.shape[1] < 2 or fs <= 0:
        raise ValueError("Expected 2D windows and a positive sample rate")
    frequencies, power = welch(values, fs=fs, nperseg=min(values.shape[1], round(fs)), axis=1)
    low, high = config["mains_band_hz"]
    mains = power[:, (frequencies >= low) & (frequencies <= high)].sum(axis=1)
    total = power.sum(axis=1)
    ratio = np.divide(mains, total, out=np.zeros_like(mains), where=total > 0)
    return pd.DataFrame({
        "quality_flat": (values.std(axis=1) < float(config["flat_std_uv"])).astype(np.uint8),
        "quality_amplitude": (np.abs(values).max(axis=1) > float(config["amplitude_uv"])).astype(np.uint8),
        "quality_mains": (ratio > float(config["mains_ratio"])).astype(np.uint8),
    })


def _view_windows(x: np.ndarray, fs: float, window_s: float, step_s: float) -> np.ndarray:
    """Return a read-only strided view of full windows."""
    size, step = round(fs * window_s), round(fs * step_s)
    if size < 2 or step < 1:
        raise ValueError("Invalid window geometry")
    if len(x) < size:
        return np.empty((0, size))
    return np.lib.stride_tricks.sliding_window_view(x, size)[::step]


def build_causal_features(config_path: str | Path = "config.yaml") -> pd.DataFrame:
    """Rebuild features from local EDFs using causal filters and pre-filter quality."""
    config = load_config(config_path)
    data, settings = config["data"], config["phase6"]
    annotations = pd.read_csv(data["annotations_file"])
    fs = float(config["target_fs"])
    output = Path(settings["causal_features_file"])
    if output.exists():
        return pd.read_parquet(output)
    frames = []
    for (patient, file), group in tqdm(annotations.groupby(["patient", "file"], sort=True),
                                       desc="Causal EEG features"):
        path = Path(data["raw_dir"]) / patient / file
        if not path.is_file():
            raise FileNotFoundError(path)
        raw, source_fs = load_channel(path, config["channel"], config["fallback_channel"])
        raw = causal_resample(raw, source_fs, fs, int(settings["resample_half_length_factor"]),
                              float(settings["resample_kaiser_beta"]))
        filtered = bandpass_filter(raw, fs, *config["bandpass"], int(config["filter_order"]), causal=True)
        filtered = notch_filter(filtered, fs, float(config["notch"]),
                                float(config["notch_quality_factor"]), causal=True)
        windows = _view_windows(filtered, fs, float(config["window_s"]), float(config["step_s"]))
        raw_windows = _view_windows(raw, fs, float(config["window_s"]), float(config["step_s"]))
        intervals = [(float(row.seizure_start_s), float(row.seizure_end_s))
                     for row in group.itertuples() if pd.notna(row.seizure_start_s)]
        labels, starts = label_windows(len(windows), fs, float(config["window_s"]),
                                       float(config["step_s"]), intervals,
                                       float(config["seizure_overlap_threshold"]))
        for left in range(0, len(windows), int(config["feature_batch_size"])):
            sl = slice(left, left + int(config["feature_batch_size"]))
            features = extract_features_batch(windows[sl], fs, config["feature_bands"],
                                              float(config["welch_segment_s"]))
            flags = quality_flags(raw_windows[sl], fs, settings["quality"])
            meta = pd.DataFrame({"patient": patient, "file": file, "window_start_s": starts[sl],
                                 "label": labels[sl], "fs": fs})
            frames.append(pd.concat([meta, features, flags], axis=1))
    result = pd.concat(frames, ignore_index=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output, index=False)
    return result


def context_features(frame: pd.DataFrame, columns: list[str], step_s: float,
                     lags: list[int], seconds: list[float]) -> pd.DataFrame:
    """Append past-only lags and rolling statistics, resetting at gaps."""
    resets = _boundaries(frame, step_s)
    values = frame[columns].to_numpy(dtype=np.float64)
    starts = np.maximum.accumulate(np.where(resets, np.arange(len(frame)), 0))
    indices = np.arange(len(frame))
    result: dict[str, np.ndarray] = {}
    for lag in lags:
        if lag < 1:
            raise ValueError("Lags must be positive")
        valid = indices - lag >= starts
        shifted = np.zeros_like(values)
        shifted[valid] = values[indices[valid] - lag]
        for j, name in enumerate(columns):
            result[f"{name}_lag{lag}"] = shifted[:, j].astype(np.float32)
    sums = np.vstack([np.zeros(values.shape[1]), np.cumsum(values, axis=0)])
    squares = np.vstack([np.zeros(values.shape[1]), np.cumsum(values**2, axis=0)])
    for duration in seconds:
        n = round(duration / step_s)
        if n < 1:
            raise ValueError("Rolling duration must span at least one step")
        left = np.maximum(starts, indices - n)
        count = (indices - left)[:, None]
        mean = np.divide(sums[indices] - sums[left], count, out=np.zeros_like(values), where=count > 0)
        variance = np.divide(squares[indices] - squares[left], count,
                             out=np.zeros_like(values), where=count > 0) - mean**2
        for j, name in enumerate(columns):
            result[f"{name}_mean{duration:g}s"] = mean[:, j].astype(np.float32)
            result[f"{name}_std{duration:g}s"] = np.sqrt(np.maximum(variance[:, j], 0)).astype(np.float32)
    return pd.DataFrame(result, index=frame.index)
