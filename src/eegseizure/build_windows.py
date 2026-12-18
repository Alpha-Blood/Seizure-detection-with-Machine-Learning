"""Build a Parquet dataset of preprocessed, labeled EEG windows."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from eegseizure.config import load_config
from eegseizure.data.annotations import build_annotations
from eegseizure.data.loader import load_channel
from eegseizure.preprocess import bandpass_filter, notch_filter, resample_to
from eegseizure.windowing import label_windows, make_windows


def build_window_table(config_path: str | Path = "config.yaml") -> pd.DataFrame:
    """Process all available configured EDF files and persist their windows."""
    config = load_config(config_path)
    data_cfg = config["data"]
    annotations_path = Path(data_cfg["annotations_file"])
    if not annotations_path.exists():
        annotations = build_annotations(data_cfg["raw_dir"], config["patients"], annotations_path)
    else:
        annotations = pd.read_csv(annotations_path)

    destination = Path(data_cfg["windows_file"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    writer: pq.ParquetWriter | None = None
    patient_counts: dict[str, list[int]] = {}
    raw_dir = Path(data_cfg["raw_dir"])
    file_groups = annotations.groupby(["patient", "file"], sort=False, dropna=False)
    for (patient, filename), frame in tqdm(file_groups, total=file_groups.ngroups, desc="Building windows"):
        edf_path = raw_dir / str(patient) / str(filename)
        if not edf_path.is_file():
            warnings.warn(f"EDF listed in summary but missing locally; skipping {edf_path}")
            continue
        intervals = [(float(row.seizure_start_s), float(row.seizure_end_s))
                     for row in frame.itertuples() if pd.notna(row.seizure_start_s)
                     and pd.notna(row.seizure_end_s)]
        signal, fs = load_channel(edf_path, config["channel"], config["fallback_channel"])
        signal = resample_to(signal, fs, float(config["target_fs"]))
        fs = float(config["target_fs"])
        low, high = config["bandpass"]
        signal = bandpass_filter(signal, fs, float(low), float(high), int(config["filter_order"]))
        signal = notch_filter(signal, fs, float(config["notch"]), float(config["notch_quality_factor"]))
        windows = make_windows(signal, fs, float(config["window_s"]), float(config["step_s"]))
        labels, starts = label_windows(len(windows), fs, float(config["window_s"]),
                                       float(config["step_s"]), intervals,
                                       float(config["seizure_overlap_threshold"]))
        rows = [{"patient": patient, "file": filename, "window_start_s": float(start),
                 "label": int(label), "fs": fs, "signal": window.tolist()}
                for window, label, start in zip(windows, labels, starts)]
        if not rows:
            continue
        arrow_table = pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(destination, arrow_table.schema)
        writer.write_table(arrow_table, row_group_size=len(rows))
        totals = patient_counts.setdefault(str(patient), [0, 0])
        totals[0] += len(rows)
        totals[1] += int(labels.sum())

    if writer is not None:
        writer.close()
    if not destination.exists():
        raise RuntimeError("No EDF windows were built; check the configured raw data directory")
    counts = pd.DataFrame.from_dict(patient_counts, orient="index", columns=["windows", "seizure_windows"])
    counts.index.name = "patient"
    counts["seizure_fraction"] = counts["seizure_windows"] / counts["windows"]
    print(f"Wrote {int(counts.windows.sum()):,} windows to {destination}")
    print(counts.to_string())
    return counts.reset_index()


def main() -> None:
    """Run the configured window builder."""
    build_window_table()


if __name__ == "__main__":
    main()
