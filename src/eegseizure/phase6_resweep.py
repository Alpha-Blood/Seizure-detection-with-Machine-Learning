"""Re-evaluate cached grouped scores after a threshold-grid refinement."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from eegseizure.config import load_config
from eegseizure.phase6 import (VARIANTS, _fingerprint, _inspect_recordings, _patient_and_pooled,
                               _plot_curves, choose_threshold, processing_grid, sweep)
from eegseizure.phase6_data import META, QUALITY
from eegseizure.postprocess import AlarmTimeline
from eegseizure.splits import leave_one_patient_out, leave_one_recording_out


def validate_resweep_config(original: dict, current: dict) -> None:
    """Allow only the threshold grid to change when reusing score caches."""
    before, after = deepcopy(original), deepcopy(current)
    before["phase6"].pop("thresholds")
    after["phase6"].pop("thresholds")
    if before != after:
        raise ValueError("Score reuse requires identical configurations except for phase6.thresholds")


def resweep(config_path: str | Path = "config.yaml",
            original_config: str | Path = "data/interim/phase6_initial_config.yaml") -> pd.DataFrame:
    """Reuse verified fold scores and select thresholds again on training scores only."""
    config_path, original_config = Path(config_path), Path(original_config)
    config = load_config(config_path)
    validate_resweep_config(load_config(original_config), config)
    settings = config["phase6"]
    feature_path = Path(settings["causal_features_file"])
    annotation_path = Path(config["data"]["annotations_file"])
    cache = Path(settings["cache_dir"]) / _fingerprint(original_config, feature_path, annotation_path)
    if not cache.is_dir():
        raise FileNotFoundError(f"Original score cache not found: {cache}")
    frame = pd.read_parquet(feature_path, columns=META + QUALITY).sort_values(
        ["patient", "file", "window_start_s"]).reset_index(drop=True)
    annotations = pd.read_csv(annotation_path)
    bad = frame[QUALITY].to_numpy().any(axis=1)
    window_s, step_s = float(config["window_s"]), float(config["step_s"])
    protocols = {"lopo": leave_one_patient_out(frame, config["patients"]),
                 "within_patient_edf": [fold for patient in config["patients"]
                                        for fold in leave_one_recording_out(frame, patient)]}
    selected_rows, curve_rows, inspections = [], [], []
    for model, variant in tqdm(VARIANTS, desc="Refining threshold sweep"):
        for protocol, folds in protocols.items():
            for fold in folds:
                train, test = fold.train_indices, fold.test_indices
                name = fold.name
                patient = str(frame.patient.iloc[test[0]])
                path = cache / f"{model}_{variant}_{protocol}_{name.replace('/', '_')}.npz"
                with np.load(path) as saved:
                    train_scores, test_scores = saved["train"], saved["test"]
                if len(train_scores) != len(train) or len(test_scores) != len(test):
                    raise ValueError(f"Cached score lengths do not match {name}")
                def timeline(indices: np.ndarray) -> AlarmTimeline:
                    """Build the timeline for the specified fold rows."""
                    return AlarmTimeline.build(frame.iloc[indices], annotations, window_s, step_s,
                                               settings["early_detection_s"], settings["refractory_s"])
                train_timeline, test_timeline = timeline(train), timeline(test)
                rules = processing_grid(settings) if variant == "baseline" else [
                    {"method": "average", "n": 1, "k": 1, "name": "average_1"}]
                for rule in rules:
                    common = {"protocol": protocol, "model": model, "variant": variant,
                              "rule": rule["name"], "patient": patient, "fold": name}
                    variants = [(common, None, None)]
                    if variant == "baseline" and rule["name"] == "average_1":
                        variants.append(({**common, "variant": "quality_exclude"}, bad[train], bad[test]))
                    for labels, train_bad, test_bad in variants:
                        train_curve = sweep(train_timeline, train_scores, rule, settings, train_bad)
                        thresholds = {float(b): choose_threshold(train_curve, float(b))
                                      for b in settings["false_alarm_budgets"]}
                        test_thresholds = None if rule["name"] == "average_1" else sorted(set(thresholds.values()))
                        test_curve = sweep(test_timeline, test_scores, rule, settings, test_bad, test_thresholds)
                        lookup = {row["threshold"]: row for row in test_curve}
                        if rule["name"] == "average_1":
                            curve_rows.extend({**labels, **row} for row in test_curve)
                        for budget, threshold in thresholds.items():
                            training = next(row for row in train_curve if row["threshold"] == threshold)
                            selected_rows.append({**labels, "budget": budget, "threshold": threshold,
                                                  "train_sensitivity": training["sensitivity"],
                                                  "train_false_alarms_per_hour": training["false_alarms_per_hour"],
                                                  **lookup[threshold]})
                            if (protocol == "lopo" and model == "xgboost" and variant == "baseline" and
                                rule["name"] == "average_1" and budget == settings["inspection_budget"] and
                                patient in settings["inspect_patients"]):
                                test_meta = frame.iloc[test]
                                for _, positions in test_meta.groupby("file", sort=False).indices.items():
                                    inspections.append({"patient": patient, "meta": test_meta.iloc[positions],
                                                        "scores": test_scores[positions], "threshold": threshold})
    report = Path(settings["report_dir"])
    report.mkdir(parents=True, exist_ok=True)
    selected, curves = pd.DataFrame(selected_rows), pd.DataFrame(curve_rows)
    keys = ["protocol", "model", "variant", "rule"]
    summary = _patient_and_pooled(selected, keys + ["budget"])
    curve_summary = _patient_and_pooled(curves, keys + ["threshold"])
    selected.to_csv(report / "operating_folds.csv", index=False)
    summary.to_csv(report / "operating_points.csv", index=False)
    curve_summary.to_csv(report / "event_curves.csv", index=False)
    _plot_curves(curve_summary, Path(settings["figures_dir"]))
    _inspect_recordings(inspections, annotations, settings, Path(settings["figures_dir"]), window_s, step_s)
    return summary


if __name__ == "__main__":
    resweep()
