"""Export alarm locations for the two requested patient inspections."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from eegseizure.config import load_config
from eegseizure.phase6 import _fingerprint
from eegseizure.phase6_data import META
from eegseizure.phase6_resweep import validate_resweep_config
from eegseizure.postprocess import AlarmTimeline
from eegseizure.splits import leave_one_patient_out


def alarm_locations(timeline: AlarmTimeline, scores: np.ndarray, threshold: float,
                    refractory_s: float) -> np.ndarray:
    """Return window indices at which the thresholded alarm actually starts."""
    return timeline.alarm_indices(scores >= threshold, refractory_s)


def export_inspection(config_path: str | Path = "config.yaml") -> Path:
    """Export event locations from held-out baseline XGBoost scores."""
    config_path = Path(config_path)
    config = load_config(config_path)
    settings = config["phase6"]
    feature_path = Path(settings["causal_features_file"])
    annotation_path = Path(config["data"]["annotations_file"])
    cache_root = Path(settings["cache_dir"])
    cache = cache_root / _fingerprint(config_path, feature_path, annotation_path)
    initial = Path("data/interim/phase6_initial_config.yaml")
    if not cache.exists() and initial.exists():
        validate_resweep_config(load_config(initial), config)
        cache = cache_root / _fingerprint(initial, feature_path, annotation_path)
    frame = pd.read_parquet(feature_path, columns=META).sort_values(
        ["patient", "file", "window_start_s"]).reset_index(drop=True)
    annotations = pd.read_csv(annotation_path)
    report = Path(settings["report_dir"])
    points = pd.read_csv(report / "operating_folds.csv")
    points = points.loc[(points.protocol == "lopo") & (points.model == "xgboost") &
                        (points.variant == "baseline") & (points.rule == "average_1") &
                        (points.budget == settings["inspection_budget"])].set_index("patient")
    rows = []
    for fold in leave_one_patient_out(frame, config["patients"]):
        patient = fold.name
        if patient not in settings["inspect_patients"]:
            continue
        meta = frame.iloc[fold.test_indices].reset_index(drop=True)
        with np.load(cache / f"xgboost_baseline_lopo_{patient}.npz") as saved:
            scores = saved["test"]
        threshold = float(points.loc[patient, "threshold"])
        for file, positions in meta.groupby("file", sort=False).indices.items():
            part = meta.iloc[positions].reset_index(drop=True)
            timeline = AlarmTimeline.build(part, annotations, float(config["window_s"]),
                                           float(config["step_s"]), settings["early_detection_s"],
                                           settings["refractory_s"])
            indices = alarm_locations(timeline, scores[positions], threshold, settings["refractory_s"])
            for index in indices:
                time = timeline.times[index]
                matched = any(left <= time <= right for left, right in timeline.seizures)
                rows.append({"patient": patient, "file": file,
                             "alarm_time_s": float(part.window_start_s.iloc[index] + config["window_s"]),
                             "score": float(scores[positions[index]]), "threshold": threshold,
                             "matched_seizure": matched})
    output = report / "inspection_alarm_locations.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    return output


if __name__ == "__main__":
    print(export_inspection())
