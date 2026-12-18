"""Plot seizure and non-seizure feature distributions."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from eegseizure.config import load_config


def plot_feature_distributions(features_path: str | Path | None = None,
                               output_dir: str | Path | None = None) -> Path:
    """Save an overview histogram figure comparing feature classes."""
    config = load_config()
    features_path = Path(features_path or config["data"]["features_file"])
    output_dir = Path(output_dir or config["data"]["figures_dir"])
    frame = pd.read_parquet(features_path)
    columns = ["delta_relative_power", "theta_relative_power", "alpha_relative_power",
               "beta_relative_power", "gamma_relative_power", "hjorth_mobility",
               "line_length", "spectral_entropy", "zero_crossing_rate", "rms"]
    columns = [column for column in columns if column in frame]
    figure, axes = plt.subplots(2, 5, figsize=(16, 7), constrained_layout=True)
    for axis, column in zip(axes.flat, columns):
        for label, name in ((0, "Non-seizure"), (1, "Seizure")):
            values = frame.loc[frame.label == label, column]
            if len(values):
                axis.hist(values, bins=40, density=True, histtype="step", linewidth=1.5, label=name)
        axis.set_title(column.replace("_", " "))
        axis.legend(fontsize="small")
    figure.suptitle("EEG feature distributions by window label")
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "feature_distributions.png"
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination


if __name__ == "__main__":
    print(plot_feature_distributions())
