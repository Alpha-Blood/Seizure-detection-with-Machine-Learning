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

## Phase 5 evaluation

Run `python -m eegseizure.phase5` to tune the four algorithms and generate the reports in `reports/phase5/` and figures in `reports/figures/phase5/`. The search grids, worker count and feature families are configured in `config.yaml`. Cached fold scores in `data/interim/phase5_cache/` permit interrupted runs to resume. The final models are saved under `models/phase5/` and remain excluded from Git.

Each outer fold holds out one patient. Hyperparameters are selected by mean PR-AUC across inner patient holdouts using only the outer training patients. Final model parameters are selected using leave-one-patient-out scores across all configured patients before fitting on all available data. The held-out results describe the nested selection procedure. PR-AUC is reported as average precision. The `MEAN` rows are unweighted averages of patient metrics, with undefined latencies omitted.

Event evaluation issues each decision at the end of its four-second window. A seizure is detected when a positive decision falls within its annotated interval. Consecutive positive decisions form one alarm, and an alarm with no decision inside a seizure counts as false. False alarms per hour use the union of observed window intervals as monitoring time. Latency measures the time from seizure onset to the first positive decision within the interval. XGBoost feature importance uses the final model's normalized gain. The ablation results remove each configured feature family and retrain XGBoost in each outer fold.

Signal processing and window-label tests use synthetic signals. Model evaluation must use patient-grouped splits; never randomly split neighboring windows.

## Phase 6 operating points

Run `python -m eegseizure.phase6` to rebuild causal features and evaluate grouped operating points. The first run reads the local EDFs and can take considerable time. Fold scores are cached under `data/interim/phase6_cache/`. Run `python -m eegseizure.phase6_report` to generate the readable results summary.

The reports in `reports/phase6/` include per-patient and pooled event metrics, fold-specific training-selected thresholds and fixed-threshold curves. Figures in `reports/figures/phase6/` show operating curves and selected recordings. See [the methods](reports/phase6/methodology.md) for event definitions, protocols, normalisation and limitations.

Run `python -m eegseizure.phase6_inspect` to export alarm locations for the inspection patients, then regenerate the report. The completed experiment used a refined threshold grid after an initial coarse sweep. The local `phase6_resweep` command reuses verified score caches when the original configuration snapshot is available. A fresh `phase6` run uses the current grid directly.
