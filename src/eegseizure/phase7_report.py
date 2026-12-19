"""Summarize Phase 7 robustness and streaming verification outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from eegseizure.config import load_config
from eegseizure.phase6_report import _table


def build_report(config_path: str | Path = "config.yaml") -> Path:
    """Write a readable report from the saved Phase 7 experiment."""
    config = load_config(config_path)
    settings = config["phase7"]
    directory = Path(settings["report_dir"])
    results = pd.read_csv(directory / "results.csv")
    columns = ["training", "condition", "sensitivity", "latency_mean_s", "false_alarms_per_hour"]
    augmentation = settings["augmentation"]
    sections = ["# Phase 7 robustness and streaming",
                "## Held-out patient results",
                "XGBoost uses leave-one-patient-out evaluation. Thresholds are selected from "
                "grouped training predictions at the configured false-alarm budget. "
                "The same threshold is used for clean and perturbed test recordings.",
                _table(results.loc[results.patient == "POOLED"], columns),
                "## Per-patient results",
                _table(results.loc[results.patient != "POOLED"], ["patient", *columns]),
                "## Perturbations",
                f"Training and test use independent random seeds. The combined perturbation uses "
                f"{augmentation['noise_std_uv']} µV noise, {augmentation['drift_amplitude_uv']} µV "
                f"drift at {augmentation['drift_hz']} Hz, {augmentation['mains_amplitude_uv']} µV "
                f"mains interference at {augmentation['mains_hz']} Hz and amplitude scaling in "
                f"{augmentation['amplitude_scale_range']}. These are engineering scenarios. "
                "ADC quantisation was enabled only if the configured input-referred range was set.",
                "## Streaming equivalence"]
    for path in sorted(directory.glob("simulation_*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        sections.append(f"**{result['training']}** on {result['file']} used {result['windows']} windows. "
                        f"Maximum score difference {result['max_score_error']:.3g}; "
                        f"votes match {result['votes_match']}; alarms match {result['alarms_match']}; "
                        f"passed {result['passed']}.")
    sections += ["The simulation uses a final model fitted on all five patients and checks "
                 "implementation equivalence. Held-out performance is reported above.",
                 "## Simulation recommendation"]
    pooled_noisy = results.loc[(results.patient == "POOLED") & (results.condition == "perturbed")]
    preferred = pooled_noisy.sort_values(["sensitivity", "false_alarms_per_hour"],
                                          ascending=[False, True]).iloc[0]
    sections += [f"Use the **{preferred.training}** model for the next simulation under the "
                 "perturbed-sensitivity, then false-alarm-rate comparison. Review the clean "
                 "results and patient variation before making a deployment decision.",
                 "## Hardware status",
                 "The UNO R4 and BioAmp integration remains unverified on physical hardware. "
                 "Gain and offset are unknown, so device-specific ADC quantisation and live "
                 "recording checks are pending. See [hardware](hardware.md).",
                 "The small patient cohort and simulated perturbations limit generalisation. "
                 "These results do not establish clinical performance."]
    output = directory / "results.md"
    output.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    print(build_report())
