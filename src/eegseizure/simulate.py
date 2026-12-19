"""Compare stateful streaming against an independent causal file calculation."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter
from typing import Callable, Iterator

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eegseizure.config import load_config
from eegseizure.data.loader import load_channel
from eegseizure.features import extract_features, extract_features_batch
from eegseizure.phase6_data import _view_windows, causal_resample
from eegseizure.postprocess import AlarmTimeline, k_of_n
from eegseizure.preprocess import bandpass_filter, notch_filter
from eegseizure.realtime import Decision, StreamingDetector, chunks
from eegseizure.serial_source import serial_samples


def make_scorer(bundle: dict) -> Callable[[np.ndarray, float], float]:
    """Build the same feature and model path used by the fitted bundle."""
    config, estimator, columns = bundle["config"], bundle["estimator"], bundle["feature_columns"]
    def score(window: np.ndarray, fs: float) -> float:
        """Score one completed causal window."""
        values = extract_features(window, fs, config["feature_bands"], float(config["welch_segment_s"]))
        matrix = np.array([[values[name] for name in columns]], dtype=np.float32)
        return float(estimator.predict_proba(matrix)[0, 1])
    return score


def offline_decisions(raw: np.ndarray, source_fs: float, bundle: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute scores, vote states and alarms from the complete causal file."""
    config = bundle["config"]
    fs, p6, p7 = float(config["target_fs"]), config["phase6"], config["phase7"]
    raw = causal_resample(raw, source_fs, fs, int(p6["resample_half_length_factor"]),
                          float(p6["resample_kaiser_beta"]))
    filtered = bandpass_filter(raw, fs, *config["bandpass"], int(config["filter_order"]), causal=True)
    filtered = notch_filter(filtered, fs, float(config["notch"]), float(config["notch_quality_factor"]), causal=True)
    windows = _view_windows(filtered, fs, float(config["window_s"]), float(config["step_s"]))
    if not len(windows):
        return np.empty(0), np.empty(0, bool), np.empty(0, bool)
    features = extract_features_batch(windows, fs, config["feature_bands"], float(config["welch_segment_s"]))
    scores = bundle["estimator"].predict_proba(features[bundle["feature_columns"]].to_numpy(dtype=np.float32))[:, 1]
    resets = np.zeros(len(scores), dtype=bool)
    resets[0] = True
    votes = k_of_n(scores, resets, float(bundle["threshold"]), int(p7["voting_k"]), int(p7["voting_n"]))
    times = np.arange(len(scores)) * float(config["step_s"]) + float(config["window_s"])
    meta = pd.DataFrame({"patient": "demo", "file": "demo", "window_start_s": times - float(config["window_s"])})
    annotations = pd.DataFrame(columns=["patient", "file", "seizure_start_s", "seizure_end_s"])
    timeline = AlarmTimeline.build(meta, annotations, float(config["window_s"]), float(config["step_s"]),
                                   float(p6["early_detection_s"]), float(p6["refractory_s"]))
    alarms = np.zeros(len(scores), dtype=bool)
    alarms[timeline.alarm_indices(votes, float(p6["refractory_s"]))] = True
    return scores, votes, alarms


def run_serial(port: str, baudrate: int, source_fs: float, read_bytes: int, timeout_s: float,
               decoder: Callable[[bytes], np.ndarray], bundle: dict) -> Iterator[Decision]:
    """Yield live decisions using a device-specific decoder supplied by the caller."""
    detector = StreamingDetector(source_fs, bundle["config"], make_scorer(bundle), float(bundle["threshold"]))
    for chunk in serial_samples(port, baudrate, read_bytes, timeout_s, decoder):
        yield from detector.process(chunk)


def simulate(edf_path: str | Path | None = None, config_path: str | Path = "config.yaml",
             augmented: bool = False) -> dict:
    """Run a local EDF through chunks and save equivalence results and a plot."""
    config = load_config(config_path)
    settings = config["phase7"]
    if edf_path is None:
        annotations = pd.read_csv(config["data"]["annotations_file"])
        patient = settings.get("demo_patient", config["phase6"]["inspect_patients"][0])
        candidates = annotations.loc[(annotations.patient == patient) & annotations.seizure_start_s.notna()]
        if candidates.empty:
            raise ValueError(f"No seizure recording for demo patient {patient}")
        edf_path = Path(config["data"]["raw_dir"]) / patient / candidates.file.iloc[0]
    model_path = Path(settings["model_file"])
    if augmented:
        model_path = model_path.with_name(model_path.stem + "_augmented" + model_path.suffix)
    bundle = joblib.load(model_path)
    raw, fs = load_channel(edf_path, config["channel"], config["fallback_channel"])
    detector = StreamingDetector(fs, bundle["config"], make_scorer(bundle), float(bundle["threshold"]))
    start = perf_counter()
    decisions = [decision for chunk in chunks(raw, fs, float(settings["streaming_chunk_s"]))
                 for decision in detector.process(chunk)]
    elapsed = perf_counter() - start
    scores, votes, alarms = offline_decisions(raw, fs, bundle)
    actual = np.array([d.score for d in decisions])
    if len(actual) != len(scores):
        raise AssertionError("Streaming and offline window counts differ")
    error = float(np.max(np.abs(actual - scores))) if len(scores) else 0.0
    vote_match = np.array_equal([d.positive for d in decisions], votes)
    alarm_match = np.array_equal([d.alarm for d in decisions], alarms)
    passed = error <= float(settings["equivalence_tolerance"]) and vote_match and alarm_match
    result = {"file": Path(edf_path).name, "training": bundle["training"], "windows": len(scores),
              "alarms": int(alarms.sum()), "max_score_error": error, "votes_match": bool(vote_match),
              "alarms_match": bool(alarm_match), "passed": bool(passed), "stream_compute_s": elapsed}
    report = Path(settings["report_dir"])
    figures = Path(settings["figures_dir"])
    report.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    import json
    (report / f"simulation_{bundle['training']}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    times = np.array([d.decision_s for d in decisions])
    fig, ax = plt.subplots(figsize=(12, 4), constrained_layout=True)
    ax.plot(times / 60, actual, linewidth=0.8, label="XGBoost score")
    ax.axhline(bundle["threshold"], color="black", linestyle="--", label="Threshold")
    for time in times[alarms]:
        ax.axvline(time / 60, color="red", alpha=0.4)
    ax.set(xlabel="Recording time (minutes)", ylabel="Score",
           title=f"{Path(edf_path).name} · red lines mark alarm starts")
    ax.legend()
    fig.savefig(figures / f"simulation_{bundle['training']}.png", dpi=150)
    plt.close(fig)
    if not passed:
        raise AssertionError(f"Streaming equivalence failed: {result}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edf", type=Path)
    parser.add_argument("--augmented", action="store_true")
    args = parser.parse_args()
    print(simulate(args.edf, augmented=args.augmented))
