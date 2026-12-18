# Phase 6 methods and interpretation

## Answers about evaluation

Phase 5 merged adjacent positive windows into alarm runs. It used no refractory period, counted false runs against total monitored time, and used the estimator's default decision threshold. Its seizure matching used decisions inside the annotated seizure only.

Phase 6 counts alarm starts after merging consecutive positives and applying a 60-second refractory period. A start within 10 seconds before onset through the annotated offset detects a seizure. Other starts count as false alarms. The denominator is observed time outside annotated seizures. Latency is alarm start minus onset and can be negative.

For each outer fold, grouped out-of-fold predictions on the training portion select the threshold for each budget. Among feasible grid thresholds, selection maximizes seizure sensitivity, then minimizes false alarms per hour, then prefers the higher threshold. The fitted model is refit on all outer training rows and the selected threshold is applied unchanged to the outer test. Test rates may exceed the budget. Test curves are descriptive and do not select thresholds.

The initial sweep used increments of 0.05. After inspecting the first results, the grid was refined near zero and one because logistic scores clustered near one. The refined sweep reused the same fitted scores and selected thresholds from training data only. This refinement is post hoc, so the reported test comparisons are exploratory.

## Protocols and normalisation

Both leave-one-patient-out and within-patient seizure-bearing EDF holdout were run. The latter trains only on that patient's other EDFs and tests only the held-out seizure-bearing EDFs. It therefore does not estimate false alarms over all seizure-free recordings. Leave-one-patient-out includes all available recordings.

Logistic regression and SVM use a scaler fitted inside each training fold. Forest and XGBoost use unscaled features. Absolute and relative band powers are both included. No per-patient normalisation or alternative normalisation variants were run. The Phase 6 models use the fixed defaults in the configuration. SVM scores are sigmoid-transformed margins and are not calibrated probabilities.

## Processing and limitations

Features are rebuilt from local EDFs using one-sided FIR resampling and causal IIR filtering. The FIR startup delay is retained. Quality flags use the resampled signal before bandpass and notch filtering. Context uses prior windows only, with zero padding where history is unavailable and resets at recording boundaries and gaps. Rolling statistics use the available past windows.

The baseline grid compares moving averages, k-of-n voting and hysteresis independently. Every rule uses the same refractory period. Quality exclusion suppresses flagged decisions. Quality-feature and context variants are retrained for logistic regression and XGBoost. Quality thresholds are engineering assumptions and have not been validated as artefact detectors.

Operating points pool event counts and non-seizure hours, and weight mean latency by detected seizures. Curves use fixed thresholds on outer test data. Operating points for the secondary protocol can use different training-selected thresholds for different EDFs. Inspection plots show the recording with the most false alarms for each requested patient using the LOPO XGBoost baseline at the configured inspection budget.

Results are retrospective and based on five patients. Training-selected budgets are not guarantees for new patients. Model and rule comparisons are exploratory and require independent validation before any clinical use.
