# EEG seizure-detection project explained

## The idea in everyday language

The brain produces small electrical signals. An electroencephalogram, usually called EEG, records changes in electrical voltage at electrodes placed on the scalp. A seizure can change the patterns seen in these signals.

This project explores whether a computer can recognise seizure-associated patterns from **one EEG channel**. The long-term idea is to connect the software to a BioAmp EXG Pill and an Arduino UNO R4. The software was first developed using existing, labelled recordings from the CHB-MIT database.

This is an academic engineering prototype. Its results do not establish that it can safely diagnose epilepsy or detect seizures in a real wearer. It has not been clinically validated.

## The whole journey

Imagine listening to a long recording and checking a short section every few seconds. The computer first cleans the signal, measures useful properties of each section, and uses a trained model to assign a score. A separate rule decides when enough recent scores agree to raise an alarm.

The main steps are

1. Read a labelled EEG recording.
2. Convert and filter the signal.
3. Cut it into overlapping four-second windows.
4. Measure patterns in each window.
5. Train a model using examples with known labels.
6. Test it on people excluded from training.
7. Smooth the decisions into alarms and check behaviour under simulated noise.
8. Present the results and explain the limitations.

The Python code lives in `src/eegseizure/`. Settings are in `config.yaml`. The full checklist is in [PLAN.md](PLAN.md).

## Phase 0 — Set up the project

We created a Python package, a virtual environment, a list of dependencies, configuration settings and tests. A virtual environment keeps this project's Python packages together so that the setup can be repeated.

The first test checked that Python could import the package. Later tests use artificial signals so they can run without the private local files. Git ignores `data/` and `models/` to keep large recordings and fitted models out of the repository.

## Phase 1 — Read the recordings and labels

The project uses five CHB-MIT cases, `chb01`, `chb03`, `chb05`, `chb08` and `chb10`. The recordings are stored as EDF files, a format that can hold many signals and their sample rates. Summary text files give the start and end times of annotated seizures.

The loader reads one channel, preferring `FP1-F7` and falling back to `T7-P7`. These names identify pairs of scalp locations. The program converts the signal to microvolts, a small unit of voltage. It also records seizure-free files because they are essential for measuring false alarms.

The annotation parser writes a table of patient, file and seizure times. The exploration notebook plots a recording with a seizure highlighted. In the selected local data there are 164 files and 31 annotated seizures.

| Case | Files | Annotated seizures |
| --- | ---: | ---: |
| chb01 | 42 | 7 |
| chb03 | 38 | 7 |
| chb05 | 39 | 5 |
| chb08 | 20 | 5 |
| chb10 | 25 | 7 |

These are case identifiers from the dataset. The project treats them as separate groups for evaluation.

## Phase 2 — Clean and divide the signal

A sample is one voltage measurement. The original recordings are normally sampled at 256 measurements per second. We resample to 250 per second to match the intended software interface.

Filtering reduces unwanted frequencies. The bandpass retains roughly 0.5 to 40 Hz, and the notch reduces the 50 Hz component associated with the target mains frequency. Frequency means cycles per second, measured in hertz or Hz.

The program then makes four-second windows, moving forward by two seconds each time. At 250 Hz each window contains 1,000 samples. Adjacent windows share half their samples. A window receives a seizure label when more than half of it overlaps an annotated seizure.

The early pipeline supported zero-phase filtering for offline analysis. Later phases rebuilt features with **causal** filtering. Causal means the output uses only samples already received, which is necessary for a live stream. The causal resampling filter introduces a small startup delay.

## Phase 3 — Turn windows into measurements

A model needs a consistent set of numbers. We calculate features, which are summaries of each window.

- **Band power** measures how much signal energy lies in frequency ranges such as delta, theta, alpha, beta and gamma. Relative power divides a band’s power by total estimated power.
- **RMS and variance** describe signal size and variation.
- **Line length** adds the size of changes between adjacent samples.
- **Hjorth parameters** describe activity and aspects of how rapidly the signal changes.
- **Skewness and kurtosis** describe aspects of the distribution of signal values.
- **Spectral entropy** summarises how spread out the power is across frequencies.
- **Zero-crossing rate** measures how often the signal changes sign.

The feature table also stores the case, file, window start and label. The causal Phase 6 feature set contains 337,489 windows, of which 1,367 are labelled seizure windows, about 0.41%. The number of labelled windows differs from the number of seizures because one seizure can span many windows.

| Case | Windows | Seizure-labelled windows | Share |
| --- | ---: | ---: | ---: |
| chb01 | 72,951 | 216 | 0.30% |
| chb03 | 68,365 | 196 | 0.29% |
| chb05 | 70,166 | 277 | 0.39% |
| chb08 | 35,991 | 457 | 1.27% |
| chb10 | 90,016 | 221 | 0.25% |

## Phase 4 — Teach and test the models

Machine learning uses labelled examples to learn a relationship between features and labels. We compared logistic regression, a support vector machine, a random forest and XGBoost.

Logistic regression combines features into a score. The support vector machine learns a boundary between classes. A random forest combines many decision trees. XGBoost builds a sequence of trees that improve the model’s predictions.

The main test holds out one case, trains on the other four and repeats this for all five. This is called **leave-one-patient-out**, or LOPO. We also tested a secondary method that holds out a seizure-bearing EDF from the same case and trains on its other EDFs.

We never randomly divide neighbouring windows between training and testing. Because they overlap, that could make the test look easier than it really is. Scaling and any training-data sampling happen inside the training fold. The SVM used a cap of ten sampled negative training windows per positive window.

## Phase 5 — Measure performance and tune the models

Accuracy alone is misleading here. A model that always says “no seizure” would score highly because seizure-labelled windows are rare.

We therefore measured several things

- **Sensitivity** is the fraction of true examples or seizures detected. Always check whether a table means windows or whole seizures.
- **Specificity** is the fraction of negative windows correctly rejected.
- **Precision** is the fraction of positive window predictions that are correct.
- **PR-AUC** summarises the precision–recall trade-off across thresholds. This project reports average precision for that summary.
- **False alarms per hour** describes how often an alarm occurs during monitored non-seizure time. Its precise definition changed in Phase 6.
- **Latency** is the time from annotated seizure onset to the first matching alarm. A negative value means an alarm occurred in the allowed early interval.

We used grouped validation inside each training split to select model settings. Phase 5 compared the four algorithms, examined XGBoost feature importance and removed feature groups in separate experiments to see how performance changed. The Phase 5 event rules were simpler than the final Phase 6 rules, so their false-alarm numbers should not be compared directly.

## Phase 6 — Turn scores into useful alarm decisions

A model produces a score for each window. A **threshold** is the score above which a window is considered positive. Lowering it can find more seizures while also producing more false alarms.

We compared moving averages, voting and hysteresis. A three-of-five rule raises a positive state when at least three of the most recent five scores cross the threshold. A 60-second refractory period prevents another alarm start too soon after an alarm. Consecutive positive states are merged into one alarm event.

An alarm counts as detecting a seizure when it starts between ten seconds before onset and the annotated end. Other alarm starts count as false. We divide false alarms by observed time outside annotated seizures, in hours.

For each held-out case, thresholds were selected using grouped predictions from the training cases. We tested budgets of 10, 5, 2 and 1 false alarms per hour. A training budget is a target, so the rate on a new case can be higher.

We also tried adding past-window features and simple signal-quality flags. The quality exclusion rule removed many useful detections in this experiment. The threshold grid was refined after an initial evaluation, so these comparisons are exploratory.

At the 2/hour training budget, baseline XGBoost with three-of-five voting detected 30 of 31 seizures in the pooled LOPO results. It produced 347 false alarms over about 186.8 non-seizure hours, or 1.86 per hour. Mean latency among detected seizures was 21.1 seconds.

The pooled result hides differences between cases. For example, chb05 had about 4.71 false alarms per hour at this operating point. See the [Phase 6 tables](reports/phase6/results.md).

## Phase 7 — Test robustness and prepare live operation

Phase 7 asks whether the software still behaves sensibly when signals change and whether it can process a signal a little at a time.

### Simulated signal changes

Real recordings can contain movement, electrical interference and changes in signal size. We created a second version of each training signal with several artificial changes. We also created a separate perturbed test version using a different random seed.

- **Gaussian noise** adds small random changes to the voltage.
- **Baseline drift** slowly moves the signal up and down.
- **50 Hz interference** adds a repeating electrical component.
- **Amplitude scaling** makes the signal somewhat larger or smaller.
- **ADC quantisation** rounds values to the discrete steps of an analog-to-digital converter. The code supports a configurable approximation, but the actual device-specific experiment is still pending because BioAmp gain and offset are unknown.

We trained one XGBoost model on the original signals and another on original plus perturbed signals. Each test case was kept out of training. The threshold was selected from training data and applied unchanged to both clean and perturbed versions of the held-out case.

| Training | Test signal | Seizures detected | False alarms/hour | Mean latency |
| --- | --- | ---: | ---: | ---: |
| Original | Clean | 30/31 | 1.86 | 21.1 s |
| Original | Perturbed | 28/31 | 2.25 | 19.5 s |
| Original plus perturbed | Clean | 29/31 | 2.48 | 23.1 s |
| Original plus perturbed | Perturbed | 28/31 | 2.65 | 25.1 s |

The added training noise did not improve the pooled results in this experiment. We recommend retaining the original-trained model for the simulation. These artificial changes cannot represent every difference between clinical recordings and a wearable sensor.

The experiment used 5 µV of random noise, a 15 µV slow drift at 0.1 Hz, 10 µV of 50 Hz interference and a scale factor between 0.8 and 1.2. These are chosen simulation settings. They have not been measured on the BioAmp.

For example, the model may detect fewer seizures when the test signal is disturbed. We compare both the number of seizures detected and the number of false alarms. A lower false-alarm rate alone is not enough if the model also misses more seizures.

The held-out case never contributes its original or perturbed windows to training. A model’s threshold is chosen using only training-case predictions. Both clean and perturbed versions of the held-out case then use that same threshold.

### Streaming one chunk at a time

An offline program can read a whole file. A wearable stream arrives gradually. The streaming code therefore remembers the resampler history, filter state, recent samples and recent votes between chunks.

The simulator fed a local recording in one-second chunks. It compared the results with a separate calculation using the whole file and causal processing. For both trained models, all 1,799 window scores matched exactly, and the vote and alarm decisions matched. This verifies software agreement on that recording. The final simulation models were trained on all five cases, so this check is separate from the held-out performance test.

For an illustration of voting, suppose the threshold is 0.8 and the last five scores are 0.9, 0.2, 0.85, 0.1 and 0.95. Three scores reach the threshold, so the vote is positive. A new alarm starts only if the rule permits it. The 60-second refractory period prevents an immediate repeat. The example threshold is illustrative. The experiment selected thresholds from training data.

The streaming processor keeps a small buffer of recent samples. It also remembers filter history and recent votes. Without that memory, a filter or vote could restart at every chunk and produce different results from the file calculation.

### Arduino and BioAmp status

The proposed setup uses an Arduino UNO R4 and a BioAmp EXG Pill. The Arduino would send numbered ADC readings over USB serial. The proposed sketch, decoder and Python live reader are present. The decoder checks for missing sample numbers and converts ADC counts to input microvolts using a measured gain and offset.

The UNO R4 supports up to 14-bit ADC resolution. The proposed sketch requests 14 bits. The actual BioAmp gain, output offset, reference voltage, sample timing and signal quality still need verification on the assembled hardware.

An ADC converts a voltage into a numbered step. Fourteen bits allow 16,384 possible codes. The BioAmp amplifies the small input signal before the Arduino reads it. To convert the Arduino’s reading back to an estimate of the original signal, the software needs the amplifier’s gain and its output voltage when the input is zero. Those values are not yet known for this setup.

The proposed serial stream sends a sample number with each ADC reading. If a number is missing, the decoder stops so the software does not silently treat a gap as a continuous signal. The decoder passed synthetic frame tests. The firmware has been written and still needs compilation and testing on the board. Physical timing and serial communication also need testing.

Before attaching electrodes, follow the institution’s approved electrical-safety and human-participant procedures with a qualified supervisor. A USB connection and prototype require an appropriate isolation assessment. Battery operation alone does not establish safety.

After approved setup, healthy-signal checks can inspect blinks, jaw clenching and eyes-closed activity. These checks can reveal artefacts and signal changes. They cannot show whether the system detects seizures in people.

See [hardware status](reports/phase7/hardware.md) and [Phase 7 results](reports/phase7/results.md).

## Phase 8 — Document the work

The final reporting stage brings together the methods, results, limitations and next steps. The [project report](reports/phase8/project_report.md) contains the technical account.

The main conclusion is that the software is a promising proof of concept on this small, retrospective dataset. False alarms, detection delay, differences between patients and the untested hardware remain important limitations.

## How to explore the project

Run `python -m pytest` from the project environment to run the synthetic tests. The latest recorded run passed 41 tests.

The README contains commands for rebuilding the data pipeline. After the causal features are available, `python -m eegseizure.phase7` runs the robustness experiment. `python -m eegseizure.simulate` checks streaming agreement with file processing. These commands use local data and may take time.

The [Phase 7 figure](reports/figures/phase7/robustness.png) compares the four conditions. The [Phase 6 curves](reports/figures/phase6/curves_lopo_POOLED.png) show the relationship between sensitivity and false alarms across thresholds.
