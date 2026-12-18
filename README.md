# EEG seizure detection research pipeline

Single-channel CHB-MIT research pipeline for an academic proof of concept. This is not a medical device.

## Setup

Python 3.10 or newer is required. Create and activate a virtual environment, then install the project and its dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
pytest
```

All tunable signal and dataset parameters live in `config.yaml`. EDFs and summaries are read from its `data.raw_dir`; the checked-in workspace may keep the files outside `data/raw` to avoid duplicating large recordings. `data/` and `models/` are ignored by Git.

## Data pipeline

1. `python -m eegseizure.build_windows` parses configured patient summaries, reads local EDFs, preprocesses the selected single channel, and writes labeled windows to Parquet.
2. `python -m eegseizure.features` (or use `build_feature_table`) extracts window features.
3. `python -m eegseizure.plot_features` saves class-distribution plots under `reports/figures/`.
4. Run `notebooks/01_explore.ipynb` from the repository root to inspect seizure annotations and the selected channel.
5. `python -m eegseizure.evaluate` runs leave-one-patient-out and patient-specific seizure-recording holdout baselines; the per-fold and mean table is saved to `reports/phase4/baseline_results.csv`.

The RBF SVM keeps all positive training windows and samples at most ten negative windows per positive within each training fold. Its test rows are never sampled. Scaling is fitted inside the training fold.

Signal processing and window-label tests use synthetic signals. Model evaluation must use patient-grouped splits; never randomly split neighboring windows.
