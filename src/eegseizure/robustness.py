"""Causal, reproducible signal perturbations for robustness experiments."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from eegseizure.config import load_config
from eegseizure.data.loader import load_channel
from eegseizure.features import extract_features_batch
from eegseizure.phase6_data import META, _view_windows, causal_resample
from eegseizure.preprocess import bandpass_filter, notch_filter


def quantize(x: np.ndarray, bits: int, half_range_uv: float) -> np.ndarray:
    """Clip and quantize to an evenly spaced bipolar ADC range."""
    if bits < 1 or bits > 32 or half_range_uv <= 0:
        raise ValueError("ADC bits must be 1–32 and half range must be positive")
    levels = 2**bits - 1
    normalized = (np.clip(x, -half_range_uv, half_range_uv) + half_range_uv) / (2 * half_range_uv)
    return np.rint(normalized * levels) * (2 * half_range_uv / levels) - half_range_uv


def augment_signal(x: np.ndarray, fs: float, settings: dict, seed: int) -> np.ndarray:
    """Apply fixed-seed noise, drift, mains interference, scaling and optional ADC."""
    if fs <= 0 or np.asarray(x).ndim != 1:
        raise ValueError("Expected a one-dimensional signal and positive sample rate")
    values = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    low, high = settings["amplitude_scale_range"]
    if not 0 < low <= high:
        raise ValueError("Amplitude scale range must be positive and ordered")
    time = np.arange(len(values)) / fs
    result = values * rng.uniform(low, high)
    result = result + rng.normal(0, float(settings["noise_std_uv"]), len(values))
    result = result + float(settings["drift_amplitude_uv"]) * np.sin(
        2 * np.pi * float(settings["drift_hz"]) * time)
    result = result + float(settings["mains_amplitude_uv"]) * np.sin(
        2 * np.pi * float(settings["mains_hz"]) * time)
    bits, half_range = settings["adc_bits"], settings["adc_half_range_uv"]
    if (bits is None) != (half_range is None):
        raise ValueError("Set both ADC bits and half range, or leave both unset")
    if bits is not None:
        result = quantize(result, int(bits), float(half_range))
    return result


def recording_seed(seed: int, patient: str, file: str) -> int:
    """Derive a stable independent seed for a recording."""
    digest = sha256(f"{seed}:{patient}:{file}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def build_augmented_features(config_path: str | Path = "config.yaml") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build independently perturbed training and test features from local EDFs."""
    config = load_config(config_path)
    p6, p7 = config["phase6"], config["phase7"]
    cache = Path(p7["cache_dir"])
    cache.mkdir(parents=True, exist_ok=True)
    paths = [cache / "augmented_train.parquet", cache / "augmented_test.parquet"]
    signature = sha256(Path(config_path).read_bytes() + Path(__file__).read_bytes() +
                       Path(__file__).with_name("phase6_data.py").read_bytes()).hexdigest()
    signature_path = cache / "augmentation_signature.txt"
    if all(path.exists() for path in paths) and signature_path.exists() and signature_path.read_text() == signature:
        return pd.read_parquet(paths[0]), pd.read_parquet(paths[1])
    clean = pd.read_parquet(p6["causal_features_file"], columns=META)
    fs = float(config["target_fs"])
    frames: list[list[pd.DataFrame]] = [[], []]
    groups = clean.groupby(["patient", "file"], sort=True)
    for (patient, file), meta in tqdm(groups, total=groups.ngroups, desc="Augmented EEG features"):
        path = Path(config["data"]["raw_dir"]) / patient / file
        raw, source_fs = load_channel(path, config["channel"], config["fallback_channel"])
        raw = causal_resample(raw, source_fs, fs, int(p6["resample_half_length_factor"]),
                              float(p6["resample_kaiser_beta"]))
        for index, seed_key in enumerate(("train_seed", "test_seed")):
            perturbed = augment_signal(raw, fs, p7["augmentation"],
                                       recording_seed(int(p7["augmentation"][seed_key]), patient, file))
            filtered = bandpass_filter(perturbed, fs, *config["bandpass"], int(config["filter_order"]), causal=True)
            filtered = notch_filter(filtered, fs, float(config["notch"]),
                                    float(config["notch_quality_factor"]), causal=True)
            windows = _view_windows(filtered, fs, float(config["window_s"]), float(config["step_s"]))
            meta = meta.sort_values("window_start_s").reset_index(drop=True)
            if len(windows) != len(meta):
                raise ValueError(f"Window count mismatch for {patient}/{file}")
            for left in range(0, len(windows), int(config["feature_batch_size"])):
                sl = slice(left, left + int(config["feature_batch_size"]))
                features = extract_features_batch(windows[sl], fs, config["feature_bands"],
                                                  float(config["welch_segment_s"]))
                frames[index].append(pd.concat([meta.iloc[sl].reset_index(drop=True), features], axis=1))
    result = [pd.concat(parts, ignore_index=True) for parts in frames]
    for frame, path in zip(result, paths):
        frame.to_parquet(path, index=False)
    signature_path.write_text(signature)
    return result[0], result[1]
