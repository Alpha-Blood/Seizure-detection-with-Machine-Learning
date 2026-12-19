# EEG Seizure Detection Pipeline Plan

## Phase 0: Setup
- [x] Create project layout, package, environment setup and dependencies.
- [x] Add configuration, data/model ignores and package import smoke test.
- [x] Acceptance: `pytest` passes in the project environment.

## Phase 1: Data and annotations
- [x] Parse summary files into one row per seizure or seizure-free recording.
- [x] Load one named EDF channel (preferred and fallback) in microvolts.
- [x] Create an exploration notebook with seizure highlight and patient counts.
- [x] Acceptance: annotation counts match summaries; notebook executes; report missing channels.

## Phase 2: Preprocessing and windowing
- [x] Add resampling, bandpass and notch filters with causal modes.
- [x] Add 4 s windows, 2 s step, seizure-overlap labels and start times.
- [x] Build windows for all configured EDF files and report class balance.
- [x] Acceptance: synthetic window/label/filter tests pass.

## Phase 3: Features
- [x] Extract spectral and time-domain features; save metadata and features to Parquet.
- [x] Add synthetic feature tests and a seizure/non-seizure plot script.
- [x] Acceptance: all features finite; artifact exists; distributions plotted.

## Later phases
- [x] Phase 4: grouped splits and baseline models.
  - [x] Build patient leave-one-out folds and patient-specific seizure-bearing EDF holdout folds.
  - [x] Add fold-scoped scaling and class-weighted logistic regression, RBF SVM, Random Forest, and XGBoost.
  - [x] Produce per-fold and averaged baseline metrics from one command.
  - [x] Acceptance: synthetic split/model tests pass; no random window split is used.
- [x] Phase 5: evaluation and tuning.
  - [x] Add window and seizure metrics, false alarms per hour and detection latency.
  - [x] Select hyperparameters using nested patient grouped validation.
  - [x] Save final models, held-out predictions, feature importance and feature family ablations.
  - [x] Compare all four algorithms in reports and figures and pass synthetic tests.
- [x] Phase 6: post-processing, operating points and context.
  - [x] Evaluate merged alarm events with a refractory period and non-seizure exposure.
  - [x] Select budget thresholds on grouped training scores and report held-out curves.
  - [x] Compare causal smoothing, voting, hysteresis, context and quality variants.
  - [x] Report patient-level results, inspect alarm locations and pass synthetic tests.
  - [x] Recommend a candidate for the Phase 7 real-time simulation.
- [ ] Phase 7: robustness and hardware integration.
  - [x] Compare baseline and augmented XGBoost on grouped clean and perturbed recordings.
  - [x] Implement stateful streaming and verify agreement with causal file processing.
  - [x] Add the proposed UNO R4 stream, serial decoder and recording tools.
  - [x] Test synthetic signals and serial frames.
  - [ ] Calibrate BioAmp gain, offset and ADC reference on the physical system.
  - [ ] Evaluate device-specific quantisation and perform approved live signal-quality checks.
- [x] Phase 8: reporting.
  - [x] Write the technical report with results, limitations and future work.
  - [x] Create a plain-language project guide.
  - [x] Link the supporting tables, figures and hardware status.
