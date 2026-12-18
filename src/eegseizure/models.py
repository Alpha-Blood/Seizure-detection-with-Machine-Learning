"""Class-weighted baseline model construction."""

from __future__ import annotations

from inspect import signature
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


def build_model_zoo(y_train: np.ndarray, config: dict[str, Any]) -> dict[str, Any]:
    """Build fold-scoped baseline estimators with class imbalance weighting."""
    labels = np.asarray(y_train, dtype=np.uint8)
    positive = int(np.count_nonzero(labels == 1))
    negative = int(np.count_nonzero(labels == 0))
    if positive == 0 or negative == 0:
        raise ValueError("Training folds must contain both classes")

    model_config = config["models"]
    seed = int(config["random_state"])
    logistic_config = model_config["logistic_regression"]
    svm_config = model_config["svm_rbf"]
    forest_config = model_config["random_forest"]
    xgb_config = model_config["xgboost"]
    logistic_kwargs: dict[str, Any] = {
        "max_iter": int(logistic_config["max_iter"]),
        "class_weight": "balanced",
        "random_state": seed,
    }
    if "alpha" in signature(LogisticRegression).parameters:
        logistic_kwargs["alpha"] = 1.0 / float(logistic_config["C"])
    else:
        logistic_kwargs["C"] = float(logistic_config["C"])
    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(**logistic_kwargs)),
        ]),
        "svm_rbf": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="rbf",
                C=float(svm_config["C"]),
                gamma=svm_config["gamma"],
                class_weight="balanced",
                cache_size=float(svm_config["cache_size_mb"]),
            )),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=int(forest_config["n_estimators"]),
            max_depth=forest_config["max_depth"],
            min_samples_leaf=int(forest_config["min_samples_leaf"]),
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=int(forest_config["n_jobs"]),
        ),
        "xgboost": XGBClassifier(
            n_estimators=int(xgb_config["n_estimators"]),
            max_depth=int(xgb_config["max_depth"]),
            learning_rate=float(xgb_config["learning_rate"]),
            subsample=float(xgb_config["subsample"]),
            colsample_bytree=float(xgb_config["colsample_bytree"]),
            scale_pos_weight=negative / positive,
            random_state=seed,
            n_jobs=int(xgb_config["n_jobs"]),
            tree_method=xgb_config["tree_method"],
            eval_metric=xgb_config["eval_metric"],
        ),
    }
