"""Tests for class weighting and training-only feature scaling."""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from eegseizure.config import load_config
from eegseizure.evaluate import evaluate_folds, _svm_training_subset
from eegseizure.models import build_model_zoo
from eegseizure.splits import leave_one_patient_out


def test_model_zoo_has_requested_class_weighted_baselines() -> None:
    """Factory exposes the four planned algorithms and training-fold weights."""
    config = load_config()
    models = build_model_zoo(np.array([0, 0, 0, 1]), config)
    assert set(models) == {"logistic_regression", "svm_rbf", "random_forest", "xgboost"}
    assert isinstance(models["logistic_regression"], Pipeline)
    assert models["logistic_regression"].named_steps["classifier"].class_weight == "balanced"
    assert models["svm_rbf"].named_steps["classifier"].class_weight == "balanced"
    assert models["random_forest"].class_weight == "balanced_subsample"
    assert models["xgboost"].get_params()["scale_pos_weight"] == 3


def test_metrics_use_class_one_as_seizure() -> None:
    """Sensitivity, specificity, and precision respect the seizure positive class."""
    from eegseizure.evaluate import window_metrics

    metrics = window_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]),
                             np.array([0.1, 0.7, 0.8, 0.9]))
    assert metrics["sensitivity"] == 1.0
    assert metrics["specificity"] == 0.5
    assert metrics["precision"] == 2 / 3


def test_grouped_baseline_runner_returns_fold_and_mean_rows() -> None:
    """Small synthetic patient groups run through all four estimators."""
    rng = np.random.default_rng(12)
    pieces = []
    for patient in ("a", "b", "c"):
        labels = np.tile([0, 0, 0, 0, 1], 8)
        values = labels * 2 + rng.normal(0, 0.2, size=len(labels))
        pieces.append(pd.DataFrame({"patient": patient, "file": f"{patient}.edf",
                                    "window_start_s": np.arange(len(labels)), "label": labels,
                                    "fs": 250, "alpha_power": values}))
    frame = pd.concat(pieces, ignore_index=True)
    config = load_config()
    config["models"]["random_forest"]["n_estimators"] = 5
    config["models"]["xgboost"]["n_estimators"] = 5
    config["models"]["random_forest"]["n_jobs"] = 1
    config["models"]["xgboost"]["n_jobs"] = 1
    results = evaluate_folds(frame, leave_one_patient_out(frame), config)
    assert len(results) == 16
    assert set(results.model) == {"logistic_regression", "svm_rbf", "random_forest", "xgboost"}
    assert (results.fold == "MEAN").sum() == 4


def test_svm_subsampling_is_train_only_and_reproducible() -> None:
    """All train positives and a seeded 10:1 negative subset are selected."""
    labels = np.array([0] * 100 + [1] * 5)
    first = _svm_training_subset(labels, ratio=10, seed=9)
    second = _svm_training_subset(labels, ratio=10, seed=9)
    assert np.array_equal(first, second)
    assert len(first) == 55
    assert np.count_nonzero(labels[first] == 1) == 5
    assert np.count_nonzero(labels[first] == 0) == 50
