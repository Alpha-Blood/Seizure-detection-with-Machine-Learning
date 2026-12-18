"""Grouped baseline training and window-level fold summary generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from eegseizure.config import load_config
from eegseizure.models import build_model_zoo
from eegseizure.splits import (GroupFold, leave_one_patient_out,
                               leave_one_recording_out)
from tqdm import tqdm

_METADATA = {"patient", "file", "window_start_s", "label", "fs"}


def window_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                   scores: np.ndarray) -> dict[str, float]:
    """Calculate window-level threshold and ranking metrics."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, scores)),
    }


def _continuous_scores(estimator: object, features: np.ndarray) -> np.ndarray:
    """Return a real-valued positive class score for ranking metrics."""
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(features))[:, 1]
    return np.asarray(estimator.decision_function(features))


def _svm_training_subset(y_train: np.ndarray, ratio: int, seed: int) -> np.ndarray:
    """Return all positives and a reproducible capped sample of training negatives."""
    labels = np.asarray(y_train, dtype=np.uint8)
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
    if len(positives) == 0 or len(negatives) == 0 or ratio < 1:
        raise ValueError("SVM sampling requires both classes and a positive negative:positive ratio")
    maximum_negatives = ratio * len(positives)
    if len(negatives) > maximum_negatives:
        rng = np.random.default_rng(seed)
        negatives = np.sort(rng.choice(negatives, size=maximum_negatives, replace=False))
    return np.sort(np.concatenate([positives, negatives]))


def evaluate_folds(features: pd.DataFrame, folds: list[GroupFold],
                   config: dict) -> pd.DataFrame:
    """Fit every baseline within each grouped fold and return fold/mean rows."""
    feature_columns = [column for column in features.select_dtypes(include=[np.number]).columns
                       if column not in _METADATA]
    if not feature_columns:
        raise ValueError("No numeric feature columns remain after excluding metadata")
    x_all = features[feature_columns].to_numpy(dtype=np.float64)
    y_all = features["label"].to_numpy(dtype=np.uint8)
    rows = []
    for fold_index, fold in enumerate(tqdm(folds, desc="Grouped model folds")):
        train_y = y_all[fold.train_indices]
        test_y = y_all[fold.test_indices]
        if np.unique(train_y).size < 2:
            raise ValueError(f"Fold {fold.name!r} training data contains only one class")
        train_x = x_all[fold.train_indices]
        test_x = x_all[fold.test_indices]
        for model_name, estimator in build_model_zoo(train_y, config).items():
            if model_name == "svm_rbf":
                ratio = int(config["models"]["svm_rbf"]["negative_to_positive_ratio"])
                sample_indices = _svm_training_subset(train_y, ratio,
                                                      int(config["random_state"]) + fold_index)
                estimator.fit(train_x[sample_indices], train_y[sample_indices])
                fit_rows = len(sample_indices)
            else:
                estimator.fit(train_x, train_y)
                fit_rows = len(train_y)
            predicted = np.asarray(estimator.predict(test_x), dtype=np.uint8)
            scores = _continuous_scores(estimator, test_x)
            rows.append({"protocol": fold.protocol, "fold": fold.name, "model": model_name,
                         "train_rows": len(train_y), "fit_rows": fit_rows,
                         **window_metrics(test_y, predicted, scores)})
    fold_results = pd.DataFrame(rows)
    average_columns = ["train_rows", "fit_rows", "sensitivity", "specificity", "precision", "f1", "pr_auc"]
    averages = (fold_results.groupby(["protocol", "model"], as_index=False)
                [average_columns]
                .mean().assign(fold="MEAN"))
    return pd.concat([fold_results, averages], ignore_index=True)


def run_baseline_evaluation(config_path: str | Path = "config.yaml") -> pd.DataFrame:
    """Run primary and secondary grouped baselines and save their result table."""
    config = load_config(config_path)
    features_path = Path(config["data"]["features_file"])
    if not features_path.is_file():
        raise FileNotFoundError(f"Feature data not found: {features_path}")
    features = pd.read_parquet(features_path)
    folds = leave_one_patient_out(features, config["patients"])
    if config["evaluation"]["include_leave_one_seizure_out"]:
        for patient in config["patients"]:
            folds.extend(leave_one_recording_out(features, patient))
    results = evaluate_folds(features, folds, config)
    destination = Path(config["data"]["baseline_results_file"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(destination, index=False)
    print(f"Wrote {len(results)} fold and mean rows to {destination}")
    print(results.to_string(index=False))
    return results


def main() -> None:
    """Run the baseline experiment from the project configuration."""
    run_baseline_evaluation()


if __name__ == "__main__":
    main()
