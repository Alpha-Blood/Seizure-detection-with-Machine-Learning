"""Record calibrated serial samples and inspect healthy-signal sanity checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eegseizure.config import load_config
from eegseizure.features import extract_features_batch
from eegseizure.phase6_data import _view_windows
from eegseizure.preprocess import bandpass_filter, notch_filter
from eegseizure.serial_source import AdcLineDecoder, serial_samples


def record_samples(config: dict, seconds: float) -> np.ndarray:
    """Collect a fixed number of calibrated samples from the configured port."""
    hardware = config["phase7"]["hardware"]
    if any(hardware[key] is None for key in ("port", "gain", "offset_v")) or seconds <= 0:
        raise ValueError("A port, measured calibration and positive duration are required")
    fs = float(hardware["sample_fs"])
    decoder = AdcLineDecoder(int(hardware["adc_bits"]), float(hardware["adc_reference_v"]),
                             float(hardware["gain"]), float(hardware["offset_v"]))
    stream = serial_samples(str(hardware["port"]), int(hardware["baud_rate"]),
                            int(hardware["read_bytes"]), float(hardware["timeout_s"]), decoder)
    target = round(seconds * fs)
    pieces, count = [], 0
    try:
        for piece in stream:
            pieces.append(piece[:target - count])
            count += len(pieces[-1])
            if count >= target:
                break
    finally:
        stream.close()
    return np.concatenate(pieces)


def summarize_recording(x: np.ndarray, fs: float, config: dict) -> pd.Series:
    """Summarize causal feature medians for a signal-quality sanity check."""
    target = float(config["target_fs"])
    from eegseizure.phase6_data import causal_resample
    p6 = config["phase6"]
    signal = causal_resample(x, fs, target, int(p6["resample_half_length_factor"]),
                             float(p6["resample_kaiser_beta"]))
    signal = bandpass_filter(signal, target, *config["bandpass"], int(config["filter_order"]), causal=True)
    signal = notch_filter(signal, target, float(config["notch"]),
                          float(config["notch_quality_factor"]), causal=True)
    windows = _view_windows(signal, target, float(config["window_s"]), float(config["step_s"]))
    if not len(windows):
        raise ValueError("Recording is shorter than one full window")
    return extract_features_batch(windows, target, config["feature_bands"],
                                  float(config["welch_segment_s"])).median()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture")
    capture.add_argument("--seconds", type=float, required=True)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--condition", choices=["rest", "blink", "jaw", "eyes_closed"], required=True)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("recording", type=Path)
    args = parser.parse_args()
    config = load_config()
    if args.command == "capture":
        if args.output.exists():
            raise FileExistsError(args.output)
        signal = record_samples(config, args.seconds)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("wb") as destination:
            np.savez_compressed(destination, signal_uv=signal,
                                fs=float(config["phase7"]["hardware"]["sample_fs"]), condition=args.condition)
    else:
        with np.load(args.recording, allow_pickle=False) as recording:
            print(summarize_recording(recording["signal_uv"], float(recording["fs"]), config).to_string())
