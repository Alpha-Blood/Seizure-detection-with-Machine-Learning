"""Grouped, training-calibrated Phase 6 operating-point experiments."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

from eegseizure.config import load_config
from eegseizure.evaluate import _continuous_scores
from eegseizure.phase5 import _fit_model
from eegseizure.phase6_data import META, QUALITY, build_causal_features, context_features
from eegseizure.postprocess import AlarmTimeline, decisions
from eegseizure.splits import leave_one_patient_out, leave_one_recording_out

MODELS = ["logistic_regression", "svm_rbf", "random_forest", "xgboost"]
VARIANTS = [(m, "baseline") for m in MODELS] + [
    (m, v) for m in ("logistic_regression", "xgboost") for v in ("context", "quality_features")]
METHOD_METRICS = ["seizures", "detected", "false_alarms", "nonseizure_hours"]


def processing_grid(settings: dict) -> list[dict]:
    """Enumerate independent causal smoothing, voting and hysteresis rules."""
    rules = [{"method": "average", "n": int(n), "k": 1, "name": f"average_{n}"}
             for n in settings["moving_average_windows"]]
    rules += [{"method": "k_of_n", "n": int(n), "k": int(k), "name": f"vote_{k}_of_{n}"}
              for k, n in settings["k_of_n"]]
    rules.append({"method": "hysteresis", "n": 1, "k": 1, "name": "hysteresis"})
    return rules


def choose_threshold(curve: list[dict], budget: float) -> float:
    """Maximize training seizure sensitivity under a false-alarm budget."""
    feasible = [row for row in curve if np.isfinite(row["sensitivity"]) and
                np.isfinite(row["false_alarms_per_hour"]) and row["false_alarms_per_hour"] <= budget]
    if not feasible:
        raise ValueError("No feasible training threshold, including the no-alarm threshold")
    return float(max(feasible, key=lambda row: (row["sensitivity"], -row["false_alarms_per_hour"],
                                                row["threshold"]))["threshold"])


def sweep(timeline: AlarmTimeline, scores: np.ndarray, rule: dict, settings: dict,
          excluded: np.ndarray | None = None, thresholds: list[float] | None = None) -> list[dict]:
    """Evaluate one causal rule at each supplied threshold."""
    rows = []
    for threshold in thresholds if thresholds is not None else settings["thresholds"]:
        positive = decisions(scores, timeline.resets, float(threshold), rule["method"],
                             rule["n"], rule["k"], float(settings["hysteresis_off_ratio"]), excluded)
        rows.append({"threshold": float(threshold), **timeline.metrics(positive, float(settings["refractory_s"]))})
    return rows


def _scores(estimator: Any, x: np.ndarray, model: str) -> np.ndarray:
    """Map SVM margins monotonically to [0, 1] for a common threshold grid."""
    scores = _continuous_scores(estimator, x)
    return expit(scores) if model == "svm_rbf" else scores


def _crossfit_scores(model: str, x: np.ndarray, y: np.ndarray, groups: np.ndarray,
                     config: dict, train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Produce grouped out-of-fold training scores and refit for the outer test."""
    count = int(config["phase6"]["calibration_folds"])
    if len(np.unique(groups[train])) < count:
        raise ValueError("Insufficient training groups for threshold calibration")
    splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=int(config["random_state"]))
    training_scores = np.empty(len(train), dtype=float)
    for fit, validation in splitter.split(x[train], y[train], groups[train]):
        fit_rows, validation_rows = train[fit], train[validation]
        estimator = _fit_model(model, {}, x[fit_rows], y[fit_rows], config)
        training_scores[validation] = _scores(estimator, x[validation_rows], model)
    estimator = _fit_model(model, {}, x[train], y[train], config)
    return training_scores, _scores(estimator, x[test], model)


def _aggregate(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Pool event counts and detection-weighted latency over independent folds."""
    data = frame.copy()
    data["latency_sum"] = data.latency_mean_s.fillna(0) * data.detected
    pooled = data.groupby(keys, dropna=False, as_index=False)[METHOD_METRICS + ["latency_sum"]].sum()
    pooled["sensitivity"] = pooled.detected / pooled.seizures.replace(0, np.nan)
    pooled["false_alarms_per_hour"] = pooled.false_alarms / pooled.nonseizure_hours.replace(0, np.nan)
    pooled["latency_mean_s"] = pooled.latency_sum / pooled.detected.replace(0, np.nan)
    return pooled.drop(columns="latency_sum")


def _patient_and_pooled(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Return count-weighted patient and pooled summaries."""
    patients = _aggregate(frame, keys + ["patient"])
    pooled = _aggregate(frame, keys).assign(patient="POOLED")
    return pd.concat([patients, pooled], ignore_index=True)


def _fingerprint(config_path: Path, feature_path: Path, annotation_path: Path) -> str:
    """Fingerprint inputs and code for resumable fold-score caches."""
    digest = sha256(config_path.read_bytes())
    for path in (feature_path, annotation_path):
        stat = path.stat()
        digest.update(f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    for name in ("phase6.py", "phase6_data.py", "postprocess.py", "phase5.py", "models.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()[:20]


def _cached_scores(path: Path, model: str, x: np.ndarray, y: np.ndarray, groups: np.ndarray,
                   config: dict, train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cache fold-specific scores without retaining fitted estimators."""
    if path.exists():
        with np.load(path) as data:
            return data["train"], data["test"]
    train_scores, test_scores = _crossfit_scores(model, x, y, groups, config, train, test)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, train=train_scores, test=test_scores)
    temp.replace(path)
    return train_scores, test_scores


def _plot_curves(curves: pd.DataFrame, output: Path) -> None:
    """Plot event operating curves for each patient and the pooled recordings."""
    output.mkdir(parents=True, exist_ok=True)
    for (protocol, patient), rows in curves.loc[curves.rule == "average_1"].groupby(["protocol", "patient"]):
        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        for (model, variant), group in rows.groupby(["model", "variant"]):
            group = group.sort_values("false_alarms_per_hour")
            ax.plot(group.false_alarms_per_hour, group.sensitivity, marker=".",
                    label=f"{model} / {variant}")
        ax.set(xlabel="False alarm events per non-seizure hour", ylabel="Seizure sensitivity",
               title=f"Event operating curves · {protocol} · {patient}", xlim=(0, 20), ylim=(0, 1.02))
        ax.legend(fontsize=7)
        fig.savefig(output / f"curves_{protocol}_{patient}.png", dpi=150)
        plt.close(fig)


def _inspect_recordings(records: list[dict], annotations: pd.DataFrame, settings: dict,
                        output: Path, window_s: float, step_s: float) -> None:
    """Plot the highest false-alarm baseline XGBoost recording per requested patient."""
    output.mkdir(parents=True, exist_ok=True)
    for patient in settings["inspect_patients"]:
        candidates = [r for r in records if r["patient"] == patient]
        if not candidates:
            continue
        def false_count(record: dict) -> float:
            timeline = AlarmTimeline.build(record["meta"], annotations, window_s, step_s,
                                           settings["early_detection_s"], settings["refractory_s"])
            positive = record["scores"] >= record["threshold"]
            return timeline.metrics(positive, settings["refractory_s"])["false_alarms"]
        chosen = max(candidates, key=false_count)
        meta, scores, threshold = chosen["meta"], chosen["scores"], chosen["threshold"]
        file = str(meta.file.iloc[0])
        timeline = AlarmTimeline.build(meta, annotations, window_s, step_s,
                                       settings["early_detection_s"], settings["refractory_s"])
        times = meta.window_start_s.to_numpy() + window_s
        alarms = timeline.alarm_indices(scores >= threshold, settings["refractory_s"])
        fig, ax = plt.subplots(figsize=(12, 4), constrained_layout=True)
        ax.plot(times / 60, scores, linewidth=0.7, label="XGBoost score")
        ax.axhline(threshold, color="black", linestyle="--", label="Training-selected threshold")
        for row in annotations.loc[(annotations.patient == patient) & (annotations.file == file)].dropna(
                subset=["seizure_start_s", "seizure_end_s"]).itertuples():
            ax.axvspan(row.seizure_start_s / 60, row.seizure_end_s / 60, color="green", alpha=0.2)
        for index in alarms:
            time = times[index]
            matching = any(left <= timeline.times[index] <= right for left, right in timeline.seizures)
            ax.axvline(time / 60, color="blue" if matching else "red", alpha=0.5, linewidth=0.7)
        ax.set(xlabel="Recording time (minutes)", ylabel="Score",
               title=f"{patient} / {file} · red = false alarm, blue = detected event")
        ax.legend()
        fig.savefig(output / f"inspect_{patient}.png", dpi=150)
        plt.close(fig)


def run_phase6(config_path: str | Path = "config.yaml") -> pd.DataFrame:
    """Run grouped calibration, event sweeps and causal variants for both protocols."""
    config_path = Path(config_path)
    config = load_config(config_path)
    settings = config["phase6"]
    local = deepcopy(config)
    for name in ("random_forest", "xgboost"):
        local["models"][name]["n_jobs"] = int(settings["worker_threads"])
    frame = build_causal_features(config_path).sort_values(
        ["patient", "file", "window_start_s"]).reset_index(drop=True)
    annotations = pd.read_csv(config["data"]["annotations_file"])
    feature_path = Path(settings["causal_features_file"])
    cache = Path(settings["cache_dir"]) / _fingerprint(config_path, feature_path, Path(config["data"]["annotations_file"]))
    columns = [c for c in frame.columns if c not in META + QUALITY]
    y = frame.label.to_numpy(dtype=np.uint8)
    quality = frame[QUALITY].to_numpy(dtype=np.float32)
    bad = quality.any(axis=1)
    window_s, step_s = float(config["window_s"]), float(config["step_s"])
    protocols = {"lopo": leave_one_patient_out(frame, config["patients"]),
                 "within_patient_edf": [fold for p in config["patients"]
                                        for fold in leave_one_recording_out(frame, p)]}
    selected_rows, curve_rows, inspections = [], [], []
    for model, variant in tqdm(VARIANTS, desc="Phase 6 model variants"):
        x = frame[columns].to_numpy(dtype=np.float32)
        if variant == "quality_features":
            x = np.column_stack([x, quality])
        elif variant == "context":
            context = context_features(frame, columns, step_s, settings["context_lags"],
                                       settings["context_seconds"])
            x = np.column_stack([x, context.to_numpy(dtype=np.float32)])
            del context
        for protocol, folds in protocols.items():
            groups = (frame.patient.to_numpy() if protocol == "lopo" else frame.file.to_numpy())
            for fold in tqdm(folds, desc=f"{model} {variant} {protocol}", leave=False):
                train, test = fold.train_indices, fold.test_indices
                name = fold.name
                patient = str(frame.patient.iloc[test[0]])
                train_scores, test_scores = _cached_scores(
                    cache / f"{model}_{variant}_{protocol}_{name.replace('/', '_')}.npz",
                    model, x, y, groups, local, train, test)
                train_timeline = AlarmTimeline.build(frame.iloc[train], annotations, window_s, step_s,
                                                     settings["early_detection_s"], settings["refractory_s"])
                test_timeline = AlarmTimeline.build(frame.iloc[test], annotations, window_s, step_s,
                                                    settings["early_detection_s"], settings["refractory_s"])
                rules = processing_grid(settings) if variant == "baseline" else [
                    {"method": "average", "n": 1, "k": 1, "name": "average_1"}]
                for rule in rules:
                    train_curve = sweep(train_timeline, train_scores, rule, settings)
                    thresholds = {float(b): choose_threshold(train_curve, float(b))
                                  for b in settings["false_alarm_budgets"]}
                    test_thresholds = None if rule["name"] == "average_1" else sorted(set(thresholds.values()))
                    test_curve = sweep(test_timeline, test_scores, rule, settings,
                                       thresholds=test_thresholds)
                    lookup = {row["threshold"]: row for row in test_curve}
                    common = {"protocol": protocol, "model": model, "variant": variant,
                              "rule": rule["name"], "patient": patient, "fold": name}
                    if rule["name"] == "average_1":
                        curve_rows.extend({**common, **row} for row in test_curve)
                    for budget, threshold in thresholds.items():
                        selected_rows.append({**common, "budget": budget, "threshold": threshold,
                                              "train_sensitivity": next(r["sensitivity"] for r in train_curve
                                                                        if r["threshold"] == threshold),
                                              "train_false_alarms_per_hour": next(
                                                  r["false_alarms_per_hour"] for r in train_curve
                                                  if r["threshold"] == threshold), **lookup[threshold]})
                        if (protocol == "lopo" and model == "xgboost" and variant == "baseline" and
                            rule["name"] == "average_1" and budget == settings["inspection_budget"] and
                            patient in settings["inspect_patients"]):
                            test_meta = frame.iloc[test]
                            for _, positions in test_meta.groupby("file", sort=False).indices.items():
                                inspections.append({"patient": patient, "meta": test_meta.iloc[positions],
                                                    "scores": test_scores[positions], "threshold": threshold})
                    if variant == "baseline" and rule["name"] == "average_1":
                        excluded_train = sweep(train_timeline, train_scores, rule, settings, bad[train])
                        selected = {float(b): choose_threshold(excluded_train, float(b))
                                    for b in settings["false_alarm_budgets"]}
                        excluded_test = sweep(test_timeline, test_scores, rule, settings, bad[test])
                        excluded_lookup = {r["threshold"]: r for r in excluded_test}
                        common_ex = {**common, "variant": "quality_exclude"}
                        curve_rows.extend({**common_ex, **row} for row in excluded_test)
                        for budget, threshold in selected.items():
                            training = next(r for r in excluded_train if r["threshold"] == threshold)
                            selected_rows.append({**common_ex, "budget": budget, "threshold": threshold,
                                                  "train_sensitivity": training["sensitivity"],
                                                  "train_false_alarms_per_hour": training["false_alarms_per_hour"],
                                                  **excluded_lookup[threshold]})
    report = Path(settings["report_dir"])
    report.mkdir(parents=True, exist_ok=True)
    selected = pd.DataFrame(selected_rows)
    curves = pd.DataFrame(curve_rows)
    keys = ["protocol", "model", "variant", "rule"]
    summary = _patient_and_pooled(selected, keys + ["budget"])
    curve_summary = _patient_and_pooled(curves, keys + ["threshold"])
    selected.to_csv(report / "operating_folds.csv", index=False)
    summary.to_csv(report / "operating_points.csv", index=False)
    curve_summary.to_csv(report / "event_curves.csv", index=False)
    _plot_curves(curve_summary, Path(settings["figures_dir"]))
    _inspect_recordings(inspections, annotations, settings, Path(settings["figures_dir"]), window_s, step_s)
    print(f"Phase 6 reports saved to {report}")
    return summary


if __name__ == "__main__":
    run_phase6()
