"""Nested patient-grouped tuning, event evaluation and feature analysis."""

from __future__ import annotations

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from tqdm import tqdm

from eegseizure.config import load_config
from eegseizure.evaluate import _continuous_scores, _svm_training_subset
from eegseizure.event_metrics import prediction_metrics
from eegseizure.models import build_model_zoo

_METADATA = ["patient", "file", "window_start_s", "label", "fs"]
_MODELS = ["logistic_regression", "svm_rbf", "random_forest", "xgboost"]
_METRICS = ["sensitivity", "specificity", "precision", "f1", "pr_auc",
            "seizure_sensitivity", "false_alarms_per_hour", "latency_mean_s", "latency_median_s"]


def _fit_model(name: str, params: dict[str, Any], x: np.ndarray, y: np.ndarray,
               config: dict) -> Any:
    """Fit a configured estimator using only the supplied training rows."""
    local = deepcopy(config)
    local["models"][name].update(params)
    if name == "svm_rbf":
        local["models"][name]["cache_size_mb"] = local["phase5"]["svm_cache_size_mb"]
    estimator = build_model_zoo(y, local)[name]
    if name == "svm_rbf":
        indices = _svm_training_subset(y, int(local["models"][name]["negative_to_positive_ratio"]),
                                       int(local["random_state"]))
        x, y = x[indices], y[indices]
    estimator.fit(x, y)
    return estimator


def _predict_scores(estimator: Any, x: np.ndarray) -> np.ndarray:
    """Return continuous positive-class scores without repeating prediction."""
    return _continuous_scores(estimator, x)


def _decisions(name: str, scores: np.ndarray) -> np.ndarray:
    """Convert scores to the estimator's default binary decisions."""
    return (scores > (0.0 if name == "svm_rbf" else 0.5)).astype(np.uint8)


def _fingerprint(config_path: Path, features_path: Path, annotations_path: Path) -> str:
    """Identify inputs and implementation for safe reuse of cached scores."""
    digest = sha256(config_path.read_bytes())
    for path in (features_path, annotations_path):
        stat = path.stat()
        digest.update(f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    for name in ("phase5.py", "event_metrics.py", "models.py", "evaluate.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()[:20]


def _cached_scores(path: Path, name: str, params: dict, x: np.ndarray, y: np.ndarray,
                   train: np.ndarray, test: np.ndarray, columns: list[int], config: dict) -> np.ndarray:
    """Fit and score a fold, caching only scores from the specified held-out rows."""
    if path.exists():
        return np.load(path)["scores"]
    estimator = _fit_model(name, params, x[train][:, columns], y[train], config)
    scores = _predict_scores(estimator, x[test][:, columns])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, scores=scores)
    temporary.replace(path)
    return scores


def _select_candidate(inner_scores: dict[tuple[int, str, str], float], candidate_count: int,
                      outer_patient: str, patients: list[str]) -> int:
    """Select by mean inner validation PR-AUC, excluding the outer patient."""
    remaining = [patient for patient in patients if patient != outer_patient]
    return max(range(candidate_count), key=lambda candidate: np.mean([
        inner_scores[candidate, outer_patient, patient] for patient in remaining
    ]))


def _prefetch_svm_scores(x: np.ndarray, y: np.ndarray, patient_values: np.ndarray,
                         patients: list[str], config: dict, cache_dir: Path) -> None:
    """Compute independent SVM folds with bounded parallelism."""
    candidates = config["phase5"]["search"]["svm_rbf"]
    tasks = [(candidate, first, second) for candidate in range(len(candidates))
             for first, second in combinations(patients, 2)]
    tasks += [(candidate, patient, None) for candidate in range(len(candidates))
              for patient in patients]
    columns = list(range(x.shape[1]))

    def run_task(task: tuple[int, str, str | None]) -> None:
        candidate, first, second = task
        excluded = [first, second] if second is not None else [first]
        train = np.flatnonzero(~np.isin(patient_values, excluded))
        test = np.flatnonzero(np.isin(patient_values, excluded))
        suffix = f"inner_{candidate}_{first}_{second}" if second is not None else f"outer_{candidate}_{first}"
        _cached_scores(cache_dir / f"svm_rbf_{suffix}.npz", "svm_rbf", candidates[candidate],
                       x, y, train, test, columns, config)

    with ThreadPoolExecutor(max_workers=int(config["phase5"]["svm_fold_workers"])) as executor:
        list(tqdm(executor.map(run_task, tasks), total=len(tasks), desc="SVM grouped fits"))


def run_model_search(name: str, x: np.ndarray, y: np.ndarray, patient_values: np.ndarray,
                     patients: list[str], feature_names: list[str], config: dict,
                     cache_dir: Path, models_dir: Path) -> dict[str, Any]:
    """Run nested leave-one-patient-out selection for one model family.

    Inner fits exclude two patients. The same fit can score each excluded
    patient for the two corresponding outer folds.
    """
    candidates = config["phase5"]["search"][name]
    if name == "svm_rbf":
        _prefetch_svm_scores(x, y, patient_values, patients, config, cache_dir)
    columns = list(range(x.shape[1]))
    indices = {patient: np.flatnonzero(patient_values == patient) for patient in patients}
    inner: dict[tuple[int, str, str], float] = {}
    tuning: list[dict] = []
    for candidate, params in enumerate(candidates):
        for first, second in tqdm(list(combinations(patients, 2)),
                                  desc=f"{name} inner {candidate + 1}", leave=False):
            train = np.flatnonzero(~np.isin(patient_values, [first, second]))
            test = np.flatnonzero(np.isin(patient_values, [first, second]))
            scores = _cached_scores(cache_dir / f"{name}_inner_{candidate}_{first}_{second}.npz",
                                    name, params, x, y, train, test, columns, config)
            for outer, validation in ((first, second), (second, first)):
                mask = patient_values[test] == validation
                score = float(average_precision_score(y[test][mask], scores[mask]))
                inner[candidate, outer, validation] = score
                tuning.append({"model": name, "stage": "inner", "outer_patient": outer,
                               "validation_patient": validation, "candidate": candidate,
                               "parameters": json.dumps(params, sort_keys=True), "pr_auc": score})

    outer_scores: dict[tuple[int, str], np.ndarray] = {}
    outer_ap: dict[tuple[int, str], float] = {}
    selected: dict[str, int] = {}
    ablation: list[dict] = []
    for patient in tqdm(patients, desc=f"{name} outer", leave=False):
        train = np.flatnonzero(patient_values != patient)
        test = indices[patient]
        selected[patient] = _select_candidate(inner, len(candidates), patient, patients)
        for candidate, params in enumerate(candidates):
            scores = _cached_scores(cache_dir / f"{name}_outer_{candidate}_{patient}.npz",
                                    name, params, x, y, train, test, columns, config)
            outer_scores[candidate, patient] = scores
            score = float(average_precision_score(y[test], scores))
            outer_ap[candidate, patient] = score
            tuning.append({"model": name, "stage": "outer", "outer_patient": patient,
                           "validation_patient": patient, "candidate": candidate,
                           "parameters": json.dumps(params, sort_keys=True), "pr_auc": score})
        if name == config["phase5"]["ablation_model"]:
            chosen = selected[patient]
            full_ap = outer_ap[chosen, patient]
            for family, members in config["phase5"]["feature_families"].items():
                keep = [i for i, feature in enumerate(feature_names) if feature not in members]
                if len(keep) == len(columns) or not keep:
                    raise ValueError(f"Invalid ablation family {family!r}")
                scores = _cached_scores(
                    cache_dir / f"{name}_ablation_{chosen}_{patient}_{family}.npz",
                    name, candidates[chosen], x, y, train, test, keep, config)
                ablated_ap = float(average_precision_score(y[test], scores))
                ablation.append({"model": name, "patient": patient, "removed_family": family,
                                 "full_pr_auc": full_ap, "ablated_pr_auc": ablated_ap,
                                 "delta_pr_auc": full_ap - ablated_ap})

    final_candidate = max(range(len(candidates)), key=lambda candidate: np.mean([
        outer_ap[candidate, patient] for patient in patients
    ]))
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"{name}.joblib"
    fingerprint = cache_dir.name
    bundle = joblib.load(model_path) if model_path.exists() else None
    if bundle is None or bundle.get("fingerprint") != fingerprint:
        estimator = _fit_model(name, candidates[final_candidate], x, y, config)
        bundle = {"estimator": estimator, "feature_columns": feature_names,
                  "parameters": candidates[final_candidate], "fingerprint": fingerprint}
        joblib.dump(bundle, model_path)
    estimator = bundle["estimator"]
    importance = []
    if name == "xgboost":
        importance = [{"feature": feature, "importance": float(value)}
                      for feature, value in zip(feature_names, estimator.feature_importances_)]
    oof = {patient: outer_scores[selected[patient], patient] for patient in patients}
    return {"oof": oof, "tuning": tuning, "ablation": ablation, "importance": importance,
            "selection": {"outer": {p: candidates[selected[p]] for p in patients},
                          "final": candidates[final_candidate]}}


def _plot_reports(metrics: pd.DataFrame, predictions: pd.DataFrame, importance: pd.DataFrame,
                  ablation: pd.DataFrame, output: Path, curve_points: int) -> None:
    """Save comparison, event, precision-recall and feature analysis figures."""
    output.mkdir(parents=True, exist_ok=True)
    means = metrics.loc[metrics.patient == "MEAN"].set_index("model").reindex(_MODELS)
    for columns, filename, title in [
        (["sensitivity", "specificity", "precision", "f1", "pr_auc", "seizure_sensitivity"],
         "comparison.png", "Mean held-out patient metrics"),
        (["false_alarms_per_hour", "latency_mean_s"], "events.png", "Mean event metrics"),
    ]:
        figure, axes = plt.subplots(1, len(columns), figsize=(4 * len(columns), 4), squeeze=False,
                                    constrained_layout=True)
        for axis, column in zip(axes.flat, columns):
            axis.bar(range(len(_MODELS)), means[column])
            axis.set_xticks(range(len(_MODELS)), _MODELS, rotation=45, ha="right")
            axis.set_title(column.replace("_", " "))
        figure.suptitle(title)
        figure.savefig(output / filename, dpi=150)
        plt.close(figure)

    grid = np.linspace(0, 1, curve_points)
    figure, axis = plt.subplots(figsize=(7, 5), constrained_layout=True)
    for name, model_rows in predictions.groupby("model", sort=False):
        curves = []
        for _, patient_rows in model_rows.groupby("patient", sort=False):
            precision, recall, _ = precision_recall_curve(patient_rows.label, patient_rows.score)
            curves.append(np.interp(grid, recall[::-1], precision[::-1]))
        axis.plot(grid, np.mean(curves, axis=0), label=name)
    axis.set(xlabel="Recall", ylabel="Precision", title="Mean precision-recall curves by patient")
    axis.legend()
    figure.savefig(output / "precision_recall.png", dpi=150)
    plt.close(figure)

    if not importance.empty:
        ordered = importance.sort_values("importance")
        figure, axis = plt.subplots(figsize=(8, 7), constrained_layout=True)
        axis.barh(ordered.feature, ordered.importance)
        axis.set(title="XGBoost feature importance", xlabel="Relative gain")
        figure.savefig(output / "feature_importance.png", dpi=150)
        plt.close(figure)
    if not ablation.empty:
        effects = ablation.groupby("removed_family").delta_pr_auc.mean().sort_values()
        figure, axis = plt.subplots(figsize=(7, 4), constrained_layout=True)
        axis.barh(effects.index, effects.values)
        axis.set(title="XGBoost feature family ablation", xlabel="Full minus ablated PR-AUC")
        figure.savefig(output / "ablation.png", dpi=150)
        plt.close(figure)


def run_phase5(config_path: str | Path = "config.yaml") -> pd.DataFrame:
    """Tune within patient groups, evaluate held-out patients, and save reports."""
    config_path = Path(config_path)
    config = load_config(config_path)
    if config["phase5"]["selection_metric"] != "pr_auc":
        raise ValueError("Phase 5 currently selects candidates by PR-AUC")
    data = config["data"]
    features_path = Path(data["features_file"])
    annotations_path = Path(data["annotations_file"])
    features = pd.read_parquet(features_path)
    annotations = pd.read_csv(annotations_path)
    patients = config["patients"]
    features = features.loc[features.patient.isin(patients)].reset_index(drop=True)
    if set(features.patient.unique()) != set(patients) or len(patients) < 3:
        raise ValueError("Nested patient validation requires rows for at least three configured patients")
    feature_names = [column for column in features.select_dtypes(include=[np.number]).columns
                     if column not in _METADATA]
    x = features[feature_names].to_numpy(dtype=np.float32)
    y = features.label.to_numpy(dtype=np.uint8)
    patient_values = features.patient.to_numpy()
    fingerprint = _fingerprint(config_path, features_path, annotations_path)
    cache_dir = Path(data["phase5_cache_dir"]) / fingerprint
    report_dir = Path(data["phase5_report_dir"])
    models_dir = Path(config["phase5"]["models_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = Path(data["phase5_predictions_file"])
    predictions_path.parent.mkdir(parents=True, exist_ok=True)

    all_predictions = []
    metric_rows = []
    tuning_rows = []
    ablation_rows = []
    importance_rows = []
    selections = {}
    for name in _MODELS:
        result = run_model_search(name, x, y, patient_values, patients, feature_names, config,
                                  cache_dir, models_dir)
        selections[name] = result["selection"]
        tuning_rows.extend(result["tuning"])
        ablation_rows.extend(result["ablation"])
        importance_rows.extend(result["importance"])
        for patient in patients:
            indices = np.flatnonzero(patient_values == patient)
            metadata = features.iloc[indices][_METADATA].copy()
            scores = result["oof"][patient]
            predicted = _decisions(name, scores)
            metric_rows.append({"model": name, "patient": patient, **prediction_metrics(
                metadata, predicted, scores, annotations, float(config["window_s"]),
                float(config["step_s"]))})
            metadata["model"] = name
            metadata["score"] = scores
            metadata["prediction"] = predicted
            all_predictions.append(metadata)

    metrics = pd.DataFrame(metric_rows)
    means = metrics.groupby("model", as_index=False)[_METRICS].mean().assign(patient="MEAN")
    metrics = pd.concat([metrics, means], ignore_index=True)
    predictions = pd.concat(all_predictions, ignore_index=True)
    importance = pd.DataFrame(importance_rows, columns=["feature", "importance"])
    ablation = pd.DataFrame(ablation_rows)
    metrics.to_csv(report_dir / "metrics.csv", index=False)
    pd.DataFrame(tuning_rows).to_csv(report_dir / "tuning.csv", index=False)
    importance.to_csv(report_dir / "feature_importance.csv", index=False)
    ablation.to_csv(report_dir / "ablation.csv", index=False)
    (report_dir / "selection.json").write_text(json.dumps(selections, indent=2), encoding="utf-8")
    predictions.to_parquet(predictions_path, index=False)
    _plot_reports(metrics, predictions, importance, ablation, Path(config["phase5"]["figures_dir"]),
                  int(config["phase5"]["pr_curve_points"]))
    print(f"Phase 5 reports saved to {report_dir}")
    return metrics


if __name__ == "__main__":
    run_phase5()
