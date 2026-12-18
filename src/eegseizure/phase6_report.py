"""Create a readable Phase 6 report from the saved experiment tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from eegseizure.config import load_config
from eegseizure.phase6_data import QUALITY


def _table(frame: pd.DataFrame, columns: list[str]) -> str:
    """Format a compact Markdown table without optional dependencies."""
    def cell(value: object) -> str:
        if isinstance(value, (float, np.floating)):
            return f"{value:.3f}" if np.isfinite(value) else "—"
        return str(value)
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = ["| " + " | ".join(cell(value) for value in row) + " |"
            for row in frame[columns].itertuples(index=False, name=None)]
    return "\n".join([header, divider, *rows])


def build_report(config_path: str | Path = "config.yaml") -> Path:
    """Summarize pooled results and identify the worst baseline patient."""
    config = load_config(config_path)
    settings = config["phase6"]
    directory = Path(settings["report_dir"])
    points = pd.read_csv(directory / "operating_points.csv")
    columns = ["model", "variant", "rule", "budget", "sensitivity", "latency_mean_s",
               "false_alarms_per_hour"]
    sections = ["# Phase 6 results",
                "## Evaluation questions",
                "**(a)** False alarms are merged alarm starts with a 60-second refractory period, "
                "per non-seizure hour. Phase 5 used merged runs without a refractory period and total hours.",
                "**(b)** Thresholds are selected from grouped out-of-fold scores within each outer "
                "training fold, separately for each budget. Held-out data are used for reporting.",
                "**(c)** LOPO and within-patient seizure-bearing EDF holdout were run. "
                "Logistic regression and SVM use training-fold scaling, while tree models use raw "
                "features. Absolute and relative band powers were included. No patient-normalisation "
                "variants were run. See [methods](methodology.md) for details.",
                "All rates use alarm events per non-seizure hour. Budgets are selected on training "
                "out-of-fold scores and may be exceeded on held-out data. Latency is in seconds."]
    for protocol in points.protocol.unique():
        pooled = points.loc[(points.protocol == protocol) & (points.patient == "POOLED")]
        sections += [f"## {protocol} pooled operating points",
                     _table(pooled.sort_values(["model", "variant", "rule", "budget"]), columns)]
    budget = float(settings["inspection_budget"])
    patient = points.loc[(points.protocol == "lopo") & (points.model == "xgboost") &
                         (points.variant == "baseline") & (points.rule == "average_1") &
                         (points.budget == budget) & (points.patient != "POOLED")]
    worst = patient.sort_values(["false_alarms_per_hour", "sensitivity"], ascending=[False, True]).iloc[0]
    sections += [f"## Patient inspection at budget {budget:g}",
                 f"The highest LOPO baseline XGBoost false-alarm rate is **{worst.patient}**.",
                 _table(patient.sort_values("patient"), ["patient", "sensitivity", "latency_mean_s",
                                                         "false_alarms_per_hour"])]
    candidates = points.loc[(points.protocol == "lopo") & (points.patient == "POOLED") &
                            (points.budget == budget)].copy()
    feasible = candidates.loc[candidates.false_alarms_per_hour <= budget]
    if not feasible.empty:
        chosen = feasible.sort_values(["sensitivity", "false_alarms_per_hour", "latency_mean_s"],
                                      ascending=[False, True, True], na_position="last").iloc[0]
        sections += ["## Phase 7 candidate",
                     f"Explore **{chosen.model} / {chosen.variant} / {chosen.rule}** at the "
                     f"{budget:g}/hour training budget. It achieves held-out sensitivity "
                     f"{chosen.sensitivity:.3f}, mean latency {chosen.latency_mean_s:.3f} s and "
                     f"{chosen.false_alarms_per_hour:.3f} false alarms/hour. This choice uses "
                     "the pooled LOPO results for comparison and needs independent validation."]
        candidate_patients = points.loc[(points.protocol == "lopo") & (points.model == chosen.model) &
                                        (points.variant == chosen.variant) & (points.rule == chosen.rule) &
                                        (points.budget == budget) & (points.patient != "POOLED")]
        sections += ["### Candidate by patient", _table(candidate_patients.sort_values("patient"),
                     ["patient", "sensitivity", "latency_mean_s", "false_alarms_per_hour"])]
    else:
        sections += ["## Phase 7 candidate",
                     f"No pooled LOPO operating point met the {budget:g}/hour held-out budget. "
                     "Review the full trade-offs before choosing a simulation candidate."]
    features = pd.read_parquet(settings["causal_features_file"], columns=["patient", *QUALITY])
    quality = features.groupby("patient")[QUALITY].mean().reset_index()
    sections += ["## Fraction of windows flagged",
                 _table(quality, ["patient", *QUALITY]),
                 "Per-patient results for every rule, variant and budget are in "
                 "[operating_points.csv](operating_points.csv). Fold thresholds and training "
                 "rates are in [operating_folds.csv](operating_folds.csv). Fixed-threshold "
                 "curves are in [event_curves.csv](event_curves.csv)."]
    inspection_path = directory / "inspection_alarm_locations.csv"
    if inspection_path.exists():
        events = pd.read_csv(inspection_path)
        false = events.loc[~events.matched_seizure]
        annotations = pd.read_csv(config["data"]["annotations_file"]).drop_duplicates(["patient", "file"])
        false = false.merge(annotations[["patient", "file", "n_seizures"]], on=["patient", "file"], how="left")
        false["seizure_free_file"] = false.n_seizures == 0
        counts = false.groupby("patient").agg(false_alarms=("file", "size"),
                                              in_seizure_free_files=("seizure_free_file", "sum")).reset_index()
        sections += ["## Inspection of baseline XGBoost alarm locations",
                     _table(counts, ["patient", "false_alarms", "in_seizure_free_files"]),
                     "The plotted chb08 recording contains repeated false alarms across the recording. "
                     "Individual timestamps and scores are in "
                     "[inspection_alarm_locations.csv](inspection_alarm_locations.csv)."]
    path = directory / "results.md"
    path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    print(build_report())
