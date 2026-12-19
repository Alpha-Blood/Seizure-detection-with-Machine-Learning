"""Patient-held-out robustness experiments and final simulation models."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

from eegseizure.config import load_config
from eegseizure.phase5 import _fit_model
from eegseizure.phase6 import _patient_and_pooled, choose_threshold, sweep
from eegseizure.phase6_data import META, QUALITY
from eegseizure.postprocess import AlarmTimeline
from eegseizure.robustness import build_augmented_features


def fit_variant(x: np.ndarray, augmented: np.ndarray, y: np.ndarray, indices: np.ndarray,
                variant: str, config: dict):
    """Fit XGBoost on the specified training rows, optionally adding their perturbations."""
    train_x, train_y = x[indices], y[indices]
    if variant == "augmented":
        train_x = np.concatenate([train_x, augmented[indices]])
        train_y = np.concatenate([train_y, train_y])
    elif variant != "baseline":
        raise ValueError(f"Unknown training variant {variant}")
    return _fit_model("xgboost", {}, train_x, train_y, config)


def calibrated_scores(x: np.ndarray, augmented: np.ndarray, noisy: np.ndarray, y: np.ndarray,
                      patients: np.ndarray, train: np.ndarray, test: np.ndarray,
                      variant: str, config: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cross-fit clean training scores by patient and score both outer test conditions."""
    folds = int(config["phase6"]["calibration_folds"])
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=int(config["random_state"]))
    scores = np.empty(len(train))
    for fit, validation in splitter.split(train, y[train], patients[train]):
        estimator = fit_variant(x, augmented, y, train[fit], variant, config)
        scores[validation] = estimator.predict_proba(x[train[validation]])[:, 1]
    estimator = fit_variant(x, augmented, y, train, variant, config)
    return scores, estimator.predict_proba(x[test])[:, 1], estimator.predict_proba(noisy[test])[:, 1]


def _rule(config: dict) -> dict:
    """Return the configured causal voting rule."""
    p7 = config["phase7"]
    return {"method": "k_of_n", "k": int(p7["voting_k"]), "n": int(p7["voting_n"])}


def _timeline(frame: pd.DataFrame, annotations: pd.DataFrame, config: dict) -> AlarmTimeline:
    """Build event exposure for one sorted subset."""
    p6 = config["phase6"]
    return AlarmTimeline.build(frame, annotations, float(config["window_s"]), float(config["step_s"]),
                               float(p6["early_detection_s"]), float(p6["refractory_s"]))


def _threshold(frame: pd.DataFrame, scores: np.ndarray, annotations: pd.DataFrame, config: dict) -> float:
    """Select an operating point using grouped training predictions only."""
    curve = sweep(_timeline(frame, annotations, config), scores, _rule(config), config["phase6"])
    return choose_threshold(curve, float(config["phase7"]["false_alarm_budget"]))


def _plot(summary: pd.DataFrame, path: Path) -> None:
    """Plot pooled clean and perturbed results for both training variants."""
    path.mkdir(parents=True, exist_ok=True)
    pooled = summary.loc[summary.patient == "POOLED"].copy()
    labels = pooled.training + " / " + pooled.condition
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, metric in zip(axes, ["sensitivity", "false_alarms_per_hour", "latency_mean_s"]):
        ax.bar(range(len(pooled)), pooled[metric])
        ax.set_xticks(range(len(pooled)), labels, rotation=35, ha="right")
        ax.set_title(metric.replace("_", " "))
    fig.savefig(path / "robustness.png", dpi=150)
    plt.close(fig)


def run_phase7(config_path: str | Path = "config.yaml") -> pd.DataFrame:
    """Compare clean and augmented training under held-out clean and perturbed signals."""
    config_path = Path(config_path)
    config = load_config(config_path)
    local = deepcopy(config)
    local["models"]["xgboost"]["n_jobs"] = int(config["phase7"]["worker_threads"])
    clean = pd.read_parquet(config["phase6"]["causal_features_file"]).sort_values(
        ["patient", "file", "window_start_s"]).reset_index(drop=True)
    augmented, noisy = build_augmented_features(config_path)
    augmented = augmented.sort_values(["patient", "file", "window_start_s"]).reset_index(drop=True)
    noisy = noisy.sort_values(["patient", "file", "window_start_s"]).reset_index(drop=True)
    if not clean[META].equals(augmented[META]) or not clean[META].equals(noisy[META]):
        raise ValueError("Augmented metadata does not align with clean windows")
    columns = [c for c in clean.columns if c not in META + QUALITY]
    x, a, z = [f[columns].to_numpy(dtype=np.float32) for f in (clean, augmented, noisy)]
    y = clean.label.to_numpy(dtype=np.uint8)
    patients = clean.patient.to_numpy()
    annotations = pd.read_csv(config["data"]["annotations_file"])
    cache_root = Path(config["phase7"]["cache_dir"])
    signature = sha256(config_path.read_bytes() + Path(__file__).read_bytes() +
                       Path(__file__).with_name("robustness.py").read_bytes())
    for path in (Path(config["phase6"]["causal_features_file"]), cache_root / "augmentation_signature.txt"):
        stat = path.stat()
        signature.update(f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    cache = cache_root / signature.hexdigest()[:20]
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    oof = {variant: np.empty(len(clean)) for variant in ("baseline", "augmented")}
    for variant in oof:
        for patient in tqdm(config["patients"], desc=f"Robustness {variant}"):
            train, test = np.flatnonzero(patients != patient), np.flatnonzero(patients == patient)
            path = cache / f"{variant}_{patient}.npz"
            if path.exists():
                with np.load(path) as saved:
                    training, normal, perturbed = saved["training"], saved["normal"], saved["perturbed"]
            else:
                training, normal, perturbed = calibrated_scores(x, a, z, y, patients, train, test, variant, local)
                np.savez_compressed(path, training=training, normal=normal, perturbed=perturbed)
            threshold = _threshold(clean.iloc[train], training, annotations, config)
            oof[variant][test] = normal
            timeline = _timeline(clean.iloc[test], annotations, config)
            for condition, scores in (("clean", normal), ("perturbed", perturbed)):
                point = sweep(timeline, scores, _rule(config), config["phase6"], thresholds=[threshold])[0]
                rows.append({"patient": patient, "training": variant, "condition": condition, **point})
    folds = pd.DataFrame(rows)
    summary = _patient_and_pooled(folds, ["training", "condition"])
    report = Path(config["phase7"]["report_dir"])
    report.mkdir(parents=True, exist_ok=True)
    folds.to_csv(report / "folds.csv", index=False)
    summary.to_csv(report / "results.csv", index=False)
    model_dir = Path(config["phase7"]["model_file"]).parent
    model_dir.mkdir(parents=True, exist_ok=True)
    for variant in oof:
        threshold = _threshold(clean, oof[variant], annotations, config)
        estimator = fit_variant(x, a, y, np.arange(len(y)), variant, local)
        path = Path(config["phase7"]["model_file"])
        if variant == "augmented":
            path = path.with_name(path.stem + "_augmented" + path.suffix)
        joblib.dump({"estimator": estimator, "feature_columns": columns, "threshold": threshold,
                     "training": variant, "config": config}, path)
    _plot(summary, Path(config["phase7"]["figures_dir"]))
    print(summary.loc[summary.patient == "POOLED"].to_string(index=False))
    return summary


if __name__ == "__main__":
    run_phase7()
