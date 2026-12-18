"""Window-level spectral and time-domain EEG feature extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.integrate import trapezoid
from scipy.signal import welch
from tqdm import tqdm

from eegseizure.config import load_config


def extract_features(window: np.ndarray, fs: float,
                     bands: Mapping[str, list[float]] | None = None,
                     welch_segment_s: float | None = None) -> dict[str, float]:
    """Extract finite spectral and time-domain features from one EEG window."""
    if bands is None or welch_segment_s is None:
        config = load_config()
        bands = bands or config["feature_bands"]
        welch_segment_s = welch_segment_s or float(config["welch_segment_s"])
    result = extract_features_batch(np.asarray(window, dtype=np.float64)[None, :], fs,
                                   bands, float(welch_segment_s))
    return {key: float(value) for key, value in result.iloc[0].items()}


def extract_features_batch(windows: np.ndarray, fs: float,
                           bands: Mapping[str, list[float]],
                           welch_segment_s: float) -> pd.DataFrame:
    """Vectorized feature extraction for equal-length windows at one sample rate."""
    values = np.asarray(windows, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2 or fs <= 0 or welch_segment_s <= 0:
        raise ValueError("windows must be a 2D array with at least two samples and positive rates")
    values = np.nan_to_num(values, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    frequencies, psd = welch(values, fs=fs, nperseg=min(values.shape[1], max(2, round(welch_segment_s * fs))), axis=1)
    total_power = trapezoid(psd, frequencies, axis=1)
    features: dict[str, np.ndarray] = {}
    for name, limits in bands.items():
        mask = (frequencies >= float(limits[0])) & (frequencies <= float(limits[1]))
        power = trapezoid(psd[:, mask], frequencies[mask], axis=1) if np.count_nonzero(mask) > 1 else np.zeros(len(values))
        features[f"{name}_power"] = power
        features[f"{name}_relative_power"] = np.divide(power, total_power, out=np.zeros_like(power), where=total_power > 0)

    variance = np.var(values, axis=1)
    derivative = np.diff(values, axis=1)
    derivative_variance = np.var(derivative, axis=1)
    mobility = np.sqrt(np.divide(derivative_variance, variance, out=np.zeros_like(variance), where=variance > 0))
    second_variance = np.var(np.diff(derivative, axis=1), axis=1)
    derivative_mobility = np.sqrt(np.divide(second_variance, derivative_variance,
                                            out=np.zeros_like(variance), where=derivative_variance > 0))
    centered = values - values.mean(axis=1, keepdims=True)
    second_moment = np.mean(centered**2, axis=1)
    third_moment = np.mean(centered**3, axis=1)
    fourth_moment = np.mean(centered**4, axis=1)
    count = values.shape[1]
    skew_biased = np.divide(third_moment, second_moment**1.5,
                            out=np.zeros_like(variance), where=second_moment > 0)
    kurt_biased = np.divide(fourth_moment, second_moment**2,
                            out=np.zeros_like(variance), where=second_moment > 0) - 3
    skew_corrected = skew_biased * np.sqrt(count * (count - 1)) / (count - 2) if count > 2 else skew_biased
    kurt_corrected = ((count - 1) / ((count - 2) * (count - 3)) *
                      ((count + 1) * kurt_biased + 6)) if count > 3 else kurt_biased
    probability = np.divide(psd, psd.sum(axis=1, keepdims=True), out=np.zeros_like(psd),
                            where=psd.sum(axis=1, keepdims=True) > 0)
    entropy = -np.sum(probability * np.log2(np.maximum(probability, np.finfo(float).tiny)), axis=1)
    entropy = entropy / np.log2(psd.shape[1]) if psd.shape[1] > 1 else np.zeros(len(values))
    features.update({
        "hjorth_activity": variance,
        "hjorth_mobility": mobility,
        "hjorth_complexity": np.divide(derivative_mobility, mobility,
                                        out=np.zeros_like(mobility), where=mobility > 0),
        "line_length": np.sum(np.abs(derivative), axis=1),
        "variance": variance,
        "rms": np.sqrt(np.mean(values**2, axis=1)),
        "skewness": skew_corrected,
        "kurtosis": kurt_corrected,
        "spectral_entropy": entropy,
        "zero_crossing_rate": np.mean(np.diff(np.signbit(values), axis=1), axis=1),
    })
    frame = pd.DataFrame(features).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return frame


def build_feature_table(windows_path: str | Path | None = None,
                        output_path: str | Path | None = None,
                        config_path: str | Path = "config.yaml") -> pd.DataFrame:
    """Extract features for all stored windows and save a metadata-rich Parquet file."""
    config = load_config(config_path)
    windows_path = Path(windows_path or config["data"]["windows_file"])
    output_path = Path(output_path or config["data"]["features_file"])
    if not windows_path.is_file():
        raise FileNotFoundError(f"Window dataset not found: {windows_path}; run python -m eegseizure.build_windows")
    metadata_columns = ["patient", "file", "window_start_s", "label", "fs"]
    bands = config["feature_bands"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()
    source = pq.ParquetFile(windows_path)
    writer: pq.ParquetWriter | None = None
    rows_written = 0
    batch_size = int(config["feature_batch_size"])
    batches = source.iter_batches(batch_size=batch_size)
    for batch in tqdm(batches, total=(source.metadata.num_rows + batch_size - 1) // batch_size,
                      desc="Extracting features"):
        frame = batch.to_pandas()
        if frame["fs"].nunique() != 1:
            raise ValueError("A Parquet batch contains more than one sampling rate")
        signals = np.asarray(frame["signal"].tolist(), dtype=np.float64)
        features = extract_features_batch(signals, float(frame["fs"].iloc[0]), bands,
                                          float(config["welch_segment_s"]))
        result = pd.concat([frame[metadata_columns].reset_index(drop=True), features], axis=1)
        numeric_values = result.select_dtypes(include=[np.number]).to_numpy()
        if not np.isfinite(numeric_values).all():
            raise ValueError("Non-finite numeric feature values found")
        arrow_table = pa.Table.from_pandas(result, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(output_path, arrow_table.schema)
        writer.write_table(arrow_table, row_group_size=len(result))
        rows_written += len(result)
    if writer is not None:
        writer.close()
    if writer is None:
        raise RuntimeError("No feature rows were extracted")
    print(f"Wrote {rows_written:,} feature rows to {output_path}")
    return pd.read_parquet(output_path)


if __name__ == "__main__":
    build_feature_table()
