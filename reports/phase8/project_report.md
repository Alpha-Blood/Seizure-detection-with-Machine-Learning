# Single-channel EEG seizure detection

## Abstract

This project investigates a low-cost, single-channel EEG seizure-detection pipeline as an electrical and electronic engineering proof of concept. We used five cases from the public CHB-MIT scalp EEG database, extracted causal signal features and evaluated classical machine-learning models with patient-grouped testing. A baseline XGBoost model with three-of-five voting and a 60-second refractory period detected 30 of 31 annotated seizures in pooled leave-one-patient-out testing. It produced 347 false alarm events over 186.8 observed non-seizure hours, or 1.86 per hour, with a mean detection latency of 21.1 seconds. Under a simulated combination of noise, drift, mains interference and amplitude changes, sensitivity fell to 28 of 31 seizures and false alarms rose to 2.25 per hour. The software streamed a local recording with the same scores and alarm decisions as causal file processing. Physical BioAmp and Arduino verification remains outstanding. These results are exploratory and do not establish clinical performance.

## 1. Problem and objectives

EEG records electrical potential differences at the scalp. Seizure-associated patterns may be visible in some channels. A single-channel design reduces the number of signals the software must process and is compatible with the proposed BioAmp EXG Pill acquisition concept. It also limits the spatial information available to the detector.

The objectives were to build a reproducible pipeline, avoid leakage between training and testing, compare model families, measure event-level performance, and demonstrate causal streaming. The project aims to detect ongoing seizure-associated activity. It does not establish seizure prediction or provide a medical diagnosis.

## 2. Data and preparation

The CHB-MIT database is distributed through PhysioNet [1]. This experiment used only the five locally available cases in the table. EDF files contained the signals and summary files supplied seizure intervals.

| Case | EDF files | Seizures | Windows | Seizure-labelled windows |
| --- | ---: | ---: | ---: | ---: |
| chb01 | 42 | 7 | 72,951 | 216 |
| chb03 | 38 | 7 | 68,365 | 196 |
| chb05 | 39 | 5 | 70,166 | 277 |
| chb08 | 20 | 5 | 35,991 | 457 |
| chb10 | 25 | 7 | 90,016 | 221 |
| Total | 164 | 31 | 337,489 | 1,367 |

Approximately 0.41% of windows were labelled positive. Windows overlap, so they are not independent observations. We retained seizure-free recordings to measure false alarms over monitoring time.

The loader selected FP1-F7 where available and T7-P7 as a fallback. The two channel names describe scalp voltage differences. The hardware montage will need its own assessment because electrode placement may differ from the clinical recordings.

## 3. Signal processing and features

Signals were converted to microvolts and resampled to 250 Hz. A 0.5–40 Hz bandpass and 50 Hz notch reduced out-of-band activity and the targeted mains component. The later experiments used one-sided resampling and causal filters with state carried forward. Early offline feature generation used zero-phase filtering. Results from the two paths should be interpreted with that difference in mind.

Four-second windows advanced every two seconds. A window was labelled positive when more than half of its duration overlapped an annotated seizure. Features summarised frequency-band power, signal size and shape, Hjorth parameters, spectral entropy and zero crossings. The feature table also retained patient, recording and time information for grouping and evaluation.

## 4. Model development and evaluation

Logistic regression, an RBF support vector machine, random forest and XGBoost were compared. Class weighting addressed the large imbalance. The SVM used training-only negative undersampling to keep the computation tractable. Scaling was fitted inside training folds.

The primary protocol was leave-one-patient-out testing. Each case was held out in turn while the other four supplied training data. A secondary protocol held out a seizure-bearing EDF from a case and trained on that case’s other recordings. Its test exposure covers seizure-bearing files, so it cannot substitute for the full LOPO false-alarm estimate.

Phase 5 used nested patient-grouped validation for hyperparameter selection. Phase 6 used fixed model defaults and grouped training predictions to choose thresholds under false-alarm budgets. No random window split was used. The Phase 6 grid was refined after an initial evaluation, and the preferred model and rule were selected after reviewing results. The reported comparisons therefore remain exploratory.

### Event definitions

Each score becomes available at the end of its window. Three-of-five voting becomes positive when at least three recent window scores reach the threshold. Consecutive positive states form one alarm, and a 60-second refractory period suppresses new alarm starts soon after an accepted alarm.

An alarm start within ten seconds before seizure onset through the annotated end counts as a detection. Other alarm starts count as false. False alarms per hour divide false alarm events by observed time outside annotated seizures. Latency is the time from onset to the first matching alarm and can be negative for an early match. Mean latency includes detected seizures only.

## 5. Results

### 5.0 Initial model comparison

Phase 5 reported the unweighted mean of the held-out case metrics below. PR-AUC is average precision. These results used the earlier feature and event pipeline, so the Phase 6 operating-point results are the preferred basis for the final alarm comparison.

| Model | Window sensitivity | PR-AUC | Seizure sensitivity |
| --- | ---: | ---: | ---: |
| Logistic regression | 84.0% | 0.344 | 97.1% |
| RBF SVM | 81.4% | 0.271 | 97.1% |
| Random forest | 18.8% | 0.237 | 49.7% |
| XGBoost | 66.0% | 0.316 | 97.1% |

The averages describe the nested Phase 5 selection procedure. The later event evaluation changed the matching rules, denominator and threshold selection.

### 5.1 Operating point

The chosen simulation candidate was baseline XGBoost with three-of-five voting. A training target of two false alarms per hour was used for the Phase 7 comparison. The held-out rate can differ from that target.

| Held-out case | Detected seizures | False alarms/hour | Mean latency, s |
| --- | ---: | ---: | ---: |
| chb01 | 6/7 | 0.22 | 31.8 |
| chb03 | 7/7 | 2.48 | 22.0 |
| chb05 | 5/5 | 4.71 | 21.0 |
| chb08 | 5/5 | 1.37 | 18.8 |
| chb10 | 7/7 | 0.68 | 12.9 |
| Pooled | 30/31 | 1.86 | 21.1 |

Pooled sensitivity was 96.8%. The 347 false alarms and 186.8 non-seizure hours produced the pooled rate. The case-level values show that this rate was not uniform.

| Training budget, alarms/hour | Held-out sensitivity | Held-out false alarms/hour | Mean latency, s |
| ---: | ---: | ---: | ---: |
| 1 | 83.9% | 1.34 | 23.2 |
| 2 | 96.8% | 1.86 | 21.1 |
| 5 | 96.8% | 3.17 | 18.7 |
| 10 | 96.8% | 3.17 | 18.7 |

The 2/hour target gave the same pooled sensitivity as the higher budgets with fewer observed false alarms. It also had a longer mean latency than the 5/hour target. The [operating curves](../figures/phase6/curves_lopo_POOLED.png) and [full tables](../phase6/results.md) show the wider trade-offs.

### 5.2 Robustness experiment

Phase 7 added a combined artificial perturbation to signals and compared baseline training with training on both original and perturbed signals. Separate seeds generated training and test perturbations. The outer test case was excluded from training, and each model’s threshold was selected using its training predictions.

| Training | Held-out signal | Detected | Sensitivity | False alarms/hour | Mean latency, s |
| --- | --- | ---: | ---: | ---: | ---: |
| Baseline | Clean | 30/31 | 96.8% | 1.86 | 21.1 |
| Baseline | Perturbed | 28/31 | 90.3% | 2.25 | 19.5 |
| Augmented | Clean | 29/31 | 93.5% | 2.48 | 23.1 |
| Augmented | Perturbed | 28/31 | 90.3% | 2.65 | 25.1 |

The perturbation combined 5 µV noise, 15 µV drift at 0.1 Hz, 10 µV of 50 Hz interference and amplitude scaling between 0.8 and 1.2. These settings are illustrative. Device-specific ADC quantisation was not included because the input-referred gain and offset are unknown. Augmentation did not improve the pooled sensitivity or false-alarm rate in this experiment. [Robustness figure](../figures/phase7/robustness.png)

### 5.3 Streaming verification

The simulator fed chb08_02.edf in one-second chunks. For both final models, all 1,799 window scores matched the independent causal file calculation with a maximum absolute difference of zero. Vote states and alarm starts also matched. The final models used all five cases for training. This check demonstrates software agreement on the selected file and provides no additional held-out performance estimate.

## 6. Discussion

The results support further development of the software prototype. At the 2/hour training budget, the single-window XGBoost baseline achieved 90.3% pooled sensitivity and 1.76 false alarms/hour. Three-of-five voting achieved 96.8% and 1.86 false alarms/hour. The practical trade-off remains important. At 1.86 false alarms per hour, continuous operation would correspond to roughly 45 false alarms in 24 hours if the same rate persisted.

Detection delay matters as well. The reported 21.1 seconds is an average over detected seizures and omits missed seizures. The matching rule permits a ten-second early interval, so these results should be interpreted with the event definition in mind.

The synthetic perturbation reduced baseline sensitivity and increased false alarms. Training with the chosen perturbations did not recover the lost sensitivity and increased false alarms. This does not show that all augmentation strategies are ineffective. The experiment tested one combined perturbation scenario.

## 7. Limitations and safety

- Five cases and 31 seizures provide limited evidence about generalisation. Overlapping windows do not increase the number of independent patients.
- The source recordings are clinical scalp EEG. A wearable may have different electrode placement, gain, noise, filtering and movement artefacts.
- The operating point and preferred rule were chosen during exploratory development. An independent dataset and pre-specified evaluation are needed for confirmation.
- False alarms varied substantially across cases. Pooled rates can hide high burden for an individual.
- The proposed UNO R4 and BioAmp stream has not been verified on physical hardware. Gain, offset, reference, sample timing, clipping and device-specific quantisation remain to be checked.
- Human recording requires institutional approval and an electrical-safety assessment with appropriate isolation and supervision. Healthy recordings can assess signal quality and artefacts. They cannot validate seizure detection.

This prototype must not be used to make clinical decisions or replace established care.

## 8. Future work

First, verify the acquisition chain under approved procedures. Measure gain, offset, reference and sampling behaviour, then evaluate quantisation using the measured input range. Compare recorded artefacts and eyes-closed activity with expectations for a signal-quality check.

Next, evaluate on a larger independent patient cohort with the model, threshold and alarm rules fixed in advance. Report per-patient event sensitivity, false alarms per hour and latency. Investigate false alarms and missed seizures before considering any further clinical development.

## 9. Reproducibility

The repository contains configuration, source code, synthetic tests and summary reports. Local EDFs, feature caches and fitted models are excluded from Git. Follow the [README](../../README.md) for commands. The latest synthetic test run passed 41 tests. The Phase 7 outputs are in [results](../phase7/results.md), [folds](../phase7/folds.csv) and [hardware status](../phase7/hardware.md).

## References

1. J. Guttag, *CHB-MIT Scalp EEG Database*, version 1.0.0, PhysioNet, 2010. [DOI 10.13026/C2K01R](https://doi.org/10.13026/C2K01R).
2. A. Shoeb, *Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment*, PhD thesis, Massachusetts Institute of Technology, 2009. [MIT record](http://hdl.handle.net/1721.1/54669).
3. T. Chen and C. Guestrin, *XGBoost: A Scalable Tree Boosting System*, 2016. [Paper](https://arxiv.org/abs/1603.02754).
4. Upside Down Labs, [BioAmp EXG Pill documentation](https://docs.upsidedownlabs.tech/hardware/bioamp/bioamp-exg-pill/index.html).
5. Arduino, [UNO R4 Minima ADC resolution guide](https://docs.arduino.cc/tutorials/uno-r4-minima/adc-resolution).
6. A. L. Goldberger et al., *PhysioBank, PhysioToolkit, and PhysioNet*, Circulation, 2000. [PhysioNet citation information](https://archive.physionet.org/physiobank/database/chbmit/).
