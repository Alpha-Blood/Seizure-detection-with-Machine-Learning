# Phase 7 robustness and streaming

## Held-out patient results

XGBoost uses leave-one-patient-out evaluation. Thresholds are selected from grouped training predictions at the configured false-alarm budget. The same threshold is used for clean and perturbed test recordings.

| training | condition | sensitivity | latency_mean_s | false_alarms_per_hour |
| --- | --- | --- | --- | --- |
| augmented | clean | 0.935 | 23.138 | 2.478 |
| augmented | perturbed | 0.903 | 25.107 | 2.650 |
| baseline | clean | 0.968 | 21.133 | 1.857 |
| baseline | perturbed | 0.903 | 19.536 | 2.248 |

## Per-patient results

| patient | training | condition | sensitivity | latency_mean_s | false_alarms_per_hour |
| --- | --- | --- | --- | --- | --- |
| chb01 | augmented | clean | 0.714 | 36.800 | 0.297 |
| chb03 | augmented | clean | 1.000 | 30.286 | 1.689 |
| chb05 | augmented | clean | 1.000 | 20.200 | 7.903 |
| chb08 | augmented | clean | 1.000 | 18.000 | 1.519 |
| chb10 | augmented | clean | 1.000 | 12.000 | 1.002 |
| chb01 | augmented | perturbed | 0.571 | 39.500 | 0.173 |
| chb03 | augmented | perturbed | 1.000 | 28.000 | 2.217 |
| chb05 | augmented | perturbed | 1.000 | 36.200 | 7.414 |
| chb08 | augmented | perturbed | 1.000 | 18.400 | 1.873 |
| chb10 | augmented | perturbed | 1.000 | 10.857 | 1.583 |
| chb01 | baseline | clean | 0.857 | 31.833 | 0.223 |
| chb03 | baseline | clean | 1.000 | 22.000 | 2.481 |
| chb05 | baseline | clean | 1.000 | 21.000 | 4.711 |
| chb08 | baseline | clean | 1.000 | 18.800 | 1.367 |
| chb10 | baseline | clean | 1.000 | 12.857 | 0.681 |
| chb01 | baseline | perturbed | 0.571 | 32.500 | 0.396 |
| chb03 | baseline | perturbed | 1.000 | 24.286 | 3.141 |
| chb05 | baseline | perturbed | 1.000 | 19.800 | 4.994 |
| chb08 | baseline | perturbed | 1.000 | 15.200 | 1.468 |
| chb10 | baseline | perturbed | 1.000 | 10.286 | 1.243 |

## Perturbations

Training and test use independent random seeds. The combined perturbation uses 5.0 µV noise, 15.0 µV drift at 0.1 Hz, 10.0 µV mains interference at 50.0 Hz and amplitude scaling in [0.8, 1.2]. These are engineering scenarios. ADC quantisation was enabled only if the configured input-referred range was set.

## Streaming equivalence

**augmented** on chb08_02.edf used 1799 windows. Maximum score difference 0; votes match True; alarms match True; passed True.

**baseline** on chb08_02.edf used 1799 windows. Maximum score difference 0; votes match True; alarms match True; passed True.

The simulation uses a final model fitted on all five patients and checks implementation equivalence. Held-out performance is reported above.

## Simulation recommendation

Use the **baseline** model for the next simulation under the perturbed-sensitivity, then false-alarm-rate comparison. Review the clean results and patient variation before making a deployment decision.

## Hardware status

The UNO R4 and BioAmp integration remains unverified on physical hardware. Gain and offset are unknown, so device-specific ADC quantisation and live recording checks are pending. See [hardware](hardware.md).

The small patient cohort and simulated perturbations limit generalisation. These results do not establish clinical performance.
