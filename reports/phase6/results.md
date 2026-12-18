# Phase 6 results

## Evaluation questions

**(a)** False alarms are merged alarm starts with a 60-second refractory period, per non-seizure hour. Phase 5 used merged runs without a refractory period and total hours.

**(b)** Thresholds are selected from grouped out-of-fold scores within each outer training fold, separately for each budget. Held-out data are used for reporting.

**(c)** LOPO and within-patient seizure-bearing EDF holdout were run. Logistic regression and SVM use training-fold scaling, while tree models use raw features. Absolute and relative band powers were included. No patient-normalisation variants were run. See [methods](methodology.md) for details.

All rates use alarm events per non-seizure hour. Budgets are selected on training out-of-fold scores and may be exceeded on held-out data. Latency is in seconds.

## lopo pooled operating points

| model | variant | rule | budget | sensitivity | latency_mean_s | false_alarms_per_hour |
| --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | baseline | average_1 | 1.000 | 0.226 | 22.429 | 0.059 |
| logistic_regression | baseline | average_1 | 2.000 | 0.290 | 19.000 | 0.166 |
| logistic_regression | baseline | average_1 | 5.000 | 0.774 | 26.083 | 0.541 |
| logistic_regression | baseline | average_1 | 10.000 | 0.839 | 19.615 | 1.890 |
| logistic_regression | baseline | average_2 | 1.000 | 0.290 | 25.444 | 0.128 |
| logistic_regression | baseline | average_2 | 2.000 | 0.387 | 26.083 | 0.380 |
| logistic_regression | baseline | average_2 | 5.000 | 0.839 | 28.077 | 0.407 |
| logistic_regression | baseline | average_2 | 10.000 | 0.806 | 20.120 | 1.627 |
| logistic_regression | baseline | average_3 | 1.000 | 0.484 | 27.133 | 0.080 |
| logistic_regression | baseline | average_3 | 2.000 | 0.645 | 30.400 | 0.080 |
| logistic_regression | baseline | average_3 | 5.000 | 0.839 | 20.923 | 0.867 |
| logistic_regression | baseline | average_3 | 10.000 | 0.935 | 19.207 | 2.698 |
| logistic_regression | baseline | average_5 | 1.000 | 0.484 | 29.200 | 0.080 |
| logistic_regression | baseline | average_5 | 2.000 | 0.774 | 32.417 | 0.139 |
| logistic_regression | baseline | average_5 | 5.000 | 0.871 | 22.630 | 1.092 |
| logistic_regression | baseline | average_5 | 10.000 | 0.935 | 19.690 | 3.667 |
| logistic_regression | baseline | hysteresis | 1.000 | 0.226 | 22.429 | 0.054 |
| logistic_regression | baseline | hysteresis | 2.000 | 0.290 | 19.000 | 0.161 |
| logistic_regression | baseline | hysteresis | 5.000 | 0.774 | 26.083 | 0.391 |
| logistic_regression | baseline | hysteresis | 10.000 | 0.839 | 20.923 | 1.884 |
| logistic_regression | baseline | vote_1_of_2 | 1.000 | 0.226 | 22.429 | 0.048 |
| logistic_regression | baseline | vote_1_of_2 | 2.000 | 0.290 | 19.000 | 0.364 |
| logistic_regression | baseline | vote_1_of_2 | 5.000 | 0.774 | 26.583 | 0.530 |
| logistic_regression | baseline | vote_1_of_2 | 10.000 | 0.806 | 20.200 | 2.039 |
| logistic_regression | baseline | vote_2_of_2 | 1.000 | 0.290 | 25.889 | 0.107 |
| logistic_regression | baseline | vote_2_of_2 | 2.000 | 0.355 | 28.909 | 0.145 |
| logistic_regression | baseline | vote_2_of_2 | 5.000 | 0.839 | 31.000 | 0.359 |
| logistic_regression | baseline | vote_2_of_2 | 10.000 | 0.871 | 19.444 | 2.286 |
| logistic_regression | baseline | vote_2_of_3 | 1.000 | 0.290 | 24.556 | 0.091 |
| logistic_regression | baseline | vote_2_of_3 | 2.000 | 0.355 | 27.818 | 0.343 |
| logistic_regression | baseline | vote_2_of_3 | 5.000 | 0.839 | 30.231 | 0.273 |
| logistic_regression | baseline | vote_2_of_3 | 10.000 | 0.839 | 19.500 | 2.398 |
| logistic_regression | baseline | vote_3_of_5 | 1.000 | 0.323 | 23.800 | 0.064 |
| logistic_regression | baseline | vote_3_of_5 | 2.000 | 0.581 | 31.778 | 0.059 |
| logistic_regression | baseline | vote_3_of_5 | 5.000 | 0.839 | 26.538 | 0.492 |
| logistic_regression | baseline | vote_3_of_5 | 10.000 | 0.903 | 22.214 | 1.857 |
| logistic_regression | context | average_1 | 1.000 | 0.032 | 119.000 | 0.005 |
| logistic_regression | context | average_1 | 2.000 | 0.129 | 70.500 | 0.027 |
| logistic_regression | context | average_1 | 5.000 | 0.774 | 28.583 | 1.504 |
| logistic_regression | context | average_1 | 10.000 | 0.839 | 18.769 | 2.516 |
| logistic_regression | quality_exclude | average_1 | 1.000 | 0.000 | — | 0.000 |
| logistic_regression | quality_exclude | average_1 | 2.000 | 0.000 | — | 0.000 |
| logistic_regression | quality_exclude | average_1 | 5.000 | 0.129 | 34.750 | 0.332 |
| logistic_regression | quality_exclude | average_1 | 10.000 | 0.258 | 22.875 | 1.622 |
| logistic_regression | quality_features | average_1 | 1.000 | 0.226 | 22.429 | 0.064 |
| logistic_regression | quality_features | average_1 | 2.000 | 0.290 | 18.778 | 0.166 |
| logistic_regression | quality_features | average_1 | 5.000 | 0.806 | 27.000 | 0.401 |
| logistic_regression | quality_features | average_1 | 10.000 | 0.839 | 19.615 | 1.938 |
| random_forest | baseline | average_1 | 1.000 | 0.677 | 31.095 | 0.525 |
| random_forest | baseline | average_1 | 2.000 | 0.742 | 24.609 | 1.108 |
| random_forest | baseline | average_1 | 5.000 | 0.839 | 18.615 | 2.741 |
| random_forest | baseline | average_1 | 10.000 | 0.806 | 21.400 | 4.041 |
| random_forest | baseline | average_2 | 1.000 | 0.677 | 31.810 | 0.658 |
| random_forest | baseline | average_2 | 2.000 | 0.806 | 23.400 | 1.167 |
| random_forest | baseline | average_2 | 5.000 | 0.903 | 19.107 | 1.895 |
| random_forest | baseline | average_2 | 10.000 | 0.903 | 20.036 | 3.656 |
| random_forest | baseline | average_3 | 1.000 | 0.710 | 31.636 | 0.589 |
| random_forest | baseline | average_3 | 2.000 | 0.839 | 21.846 | 1.194 |
| random_forest | baseline | average_3 | 5.000 | 0.903 | 19.179 | 2.013 |
| random_forest | baseline | average_3 | 10.000 | 0.903 | 17.464 | 2.660 |
| random_forest | baseline | average_5 | 1.000 | 0.742 | 31.174 | 0.573 |
| random_forest | baseline | average_5 | 2.000 | 0.839 | 29.231 | 0.632 |
| random_forest | baseline | average_5 | 5.000 | 0.903 | 20.071 | 1.713 |
| random_forest | baseline | average_5 | 10.000 | 0.903 | 18.929 | 2.350 |
| random_forest | baseline | hysteresis | 1.000 | 0.677 | 31.095 | 0.728 |
| random_forest | baseline | hysteresis | 2.000 | 0.742 | 24.609 | 1.113 |
| random_forest | baseline | hysteresis | 5.000 | 0.839 | 18.538 | 2.783 |
| random_forest | baseline | hysteresis | 10.000 | 0.806 | 20.840 | 4.175 |
| random_forest | baseline | vote_1_of_2 | 1.000 | 0.677 | 31.095 | 0.728 |
| random_forest | baseline | vote_1_of_2 | 2.000 | 0.742 | 24.609 | 1.113 |
| random_forest | baseline | vote_1_of_2 | 5.000 | 0.839 | 20.769 | 2.778 |
| random_forest | baseline | vote_1_of_2 | 10.000 | 0.806 | 20.840 | 4.165 |
| random_forest | baseline | vote_2_of_2 | 1.000 | 0.710 | 32.227 | 0.557 |
| random_forest | baseline | vote_2_of_2 | 2.000 | 0.806 | 24.720 | 0.996 |
| random_forest | baseline | vote_2_of_2 | 5.000 | 0.871 | 22.704 | 1.311 |
| random_forest | baseline | vote_2_of_2 | 10.000 | 0.871 | 19.741 | 2.136 |
| random_forest | baseline | vote_2_of_3 | 1.000 | 0.710 | 31.500 | 0.546 |
| random_forest | baseline | vote_2_of_3 | 2.000 | 0.806 | 22.880 | 1.049 |
| random_forest | baseline | vote_2_of_3 | 5.000 | 0.903 | 21.964 | 1.504 |
| random_forest | baseline | vote_2_of_3 | 10.000 | 0.903 | 21.464 | 1.927 |
| random_forest | baseline | vote_3_of_5 | 1.000 | 0.742 | 28.739 | 0.359 |
| random_forest | baseline | vote_3_of_5 | 2.000 | 0.839 | 27.077 | 0.632 |
| random_forest | baseline | vote_3_of_5 | 5.000 | 0.935 | 22.379 | 0.840 |
| random_forest | baseline | vote_3_of_5 | 10.000 | 0.903 | 22.036 | 1.750 |
| random_forest | quality_exclude | average_1 | 1.000 | 0.129 | 25.500 | 0.107 |
| random_forest | quality_exclude | average_1 | 2.000 | 0.194 | 20.000 | 0.177 |
| random_forest | quality_exclude | average_1 | 5.000 | 0.355 | 20.182 | 0.878 |
| random_forest | quality_exclude | average_1 | 10.000 | 0.387 | 28.667 | 3.838 |
| svm_rbf | baseline | average_1 | 1.000 | 0.581 | 35.944 | 0.241 |
| svm_rbf | baseline | average_1 | 2.000 | 0.742 | 23.130 | 1.659 |
| svm_rbf | baseline | average_1 | 5.000 | 0.871 | 17.630 | 3.892 |
| svm_rbf | baseline | average_1 | 10.000 | 0.903 | 19.286 | 8.013 |
| svm_rbf | baseline | average_2 | 1.000 | 0.742 | 29.130 | 0.626 |
| svm_rbf | baseline | average_2 | 2.000 | 0.839 | 21.615 | 0.787 |
| svm_rbf | baseline | average_2 | 5.000 | 0.871 | 17.926 | 3.383 |
| svm_rbf | baseline | average_2 | 10.000 | 0.968 | 17.200 | 8.966 |
| svm_rbf | baseline | average_3 | 1.000 | 0.839 | 25.231 | 0.321 |
| svm_rbf | baseline | average_3 | 2.000 | 0.871 | 21.778 | 1.220 |
| svm_rbf | baseline | average_3 | 5.000 | 0.871 | 19.037 | 3.720 |
| svm_rbf | baseline | average_3 | 10.000 | 0.935 | 16.897 | 5.524 |
| svm_rbf | baseline | average_5 | 1.000 | 0.871 | 26.815 | 0.418 |
| svm_rbf | baseline | average_5 | 2.000 | 0.871 | 23.778 | 1.204 |
| svm_rbf | baseline | average_5 | 5.000 | 0.935 | 19.517 | 3.517 |
| svm_rbf | baseline | average_5 | 10.000 | 0.935 | 18.000 | 5.974 |
| svm_rbf | baseline | hysteresis | 1.000 | 0.581 | 35.944 | 0.241 |
| svm_rbf | baseline | hysteresis | 2.000 | 0.742 | 23.130 | 1.654 |
| svm_rbf | baseline | hysteresis | 5.000 | 0.871 | 18.593 | 3.865 |
| svm_rbf | baseline | hysteresis | 10.000 | 0.903 | 20.357 | 8.110 |
| svm_rbf | baseline | vote_1_of_2 | 1.000 | 0.581 | 35.944 | 0.241 |
| svm_rbf | baseline | vote_1_of_2 | 2.000 | 0.742 | 23.130 | 1.659 |
| svm_rbf | baseline | vote_1_of_2 | 5.000 | 0.839 | 17.115 | 3.875 |
| svm_rbf | baseline | vote_1_of_2 | 10.000 | 0.871 | 18.259 | 8.136 |
| svm_rbf | baseline | vote_2_of_2 | 1.000 | 0.839 | 23.923 | 0.444 |
| svm_rbf | baseline | vote_2_of_2 | 2.000 | 0.839 | 22.692 | 1.419 |
| svm_rbf | baseline | vote_2_of_2 | 5.000 | 0.871 | 18.593 | 3.977 |
| svm_rbf | baseline | vote_2_of_2 | 10.000 | 0.968 | 20.000 | 9.260 |
| svm_rbf | baseline | vote_2_of_3 | 1.000 | 0.839 | 23.769 | 0.487 |
| svm_rbf | baseline | vote_2_of_3 | 2.000 | 0.839 | 22.538 | 1.520 |
| svm_rbf | baseline | vote_2_of_3 | 5.000 | 0.871 | 19.111 | 4.250 |
| svm_rbf | baseline | vote_2_of_3 | 10.000 | 0.968 | 18.400 | 8.945 |
| svm_rbf | baseline | vote_3_of_5 | 1.000 | 0.871 | 25.852 | 0.696 |
| svm_rbf | baseline | vote_3_of_5 | 2.000 | 0.871 | 23.704 | 1.692 |
| svm_rbf | baseline | vote_3_of_5 | 5.000 | 0.935 | 19.724 | 3.576 |
| svm_rbf | baseline | vote_3_of_5 | 10.000 | 0.935 | 17.931 | 6.932 |
| svm_rbf | quality_exclude | average_1 | 1.000 | 0.097 | 35.000 | 0.391 |
| svm_rbf | quality_exclude | average_1 | 2.000 | 0.194 | 25.833 | 0.717 |
| svm_rbf | quality_exclude | average_1 | 5.000 | 0.419 | 16.000 | 2.462 |
| svm_rbf | quality_exclude | average_1 | 10.000 | 0.516 | 12.562 | 6.857 |
| xgboost | baseline | average_1 | 1.000 | 0.871 | 27.815 | 0.450 |
| xgboost | baseline | average_1 | 2.000 | 0.903 | 21.821 | 1.756 |
| xgboost | baseline | average_1 | 5.000 | 0.935 | 20.241 | 4.389 |
| xgboost | baseline | average_1 | 10.000 | 0.935 | 19.345 | 8.565 |
| xgboost | baseline | average_2 | 1.000 | 0.806 | 20.960 | 1.012 |
| xgboost | baseline | average_2 | 2.000 | 0.935 | 23.414 | 2.189 |
| xgboost | baseline | average_2 | 5.000 | 0.968 | 20.333 | 4.486 |
| xgboost | baseline | average_2 | 10.000 | 0.968 | 15.733 | 9.105 |
| xgboost | baseline | average_3 | 1.000 | 0.871 | 22.148 | 1.536 |
| xgboost | baseline | average_3 | 2.000 | 0.935 | 19.414 | 2.227 |
| xgboost | baseline | average_3 | 5.000 | 0.968 | 20.933 | 5.610 |
| xgboost | baseline | average_3 | 10.000 | 0.968 | 22.200 | 6.782 |
| xgboost | baseline | average_5 | 1.000 | 0.903 | 23.464 | 1.504 |
| xgboost | baseline | average_5 | 2.000 | 0.968 | 24.400 | 2.612 |
| xgboost | baseline | average_5 | 5.000 | 0.968 | 23.467 | 3.892 |
| xgboost | baseline | average_5 | 10.000 | 0.968 | 22.200 | 5.085 |
| xgboost | baseline | hysteresis | 1.000 | 0.871 | 27.815 | 0.450 |
| xgboost | baseline | hysteresis | 2.000 | 0.903 | 21.821 | 1.756 |
| xgboost | baseline | hysteresis | 5.000 | 0.935 | 20.241 | 4.395 |
| xgboost | baseline | hysteresis | 10.000 | 0.935 | 19.345 | 8.570 |
| xgboost | baseline | vote_1_of_2 | 1.000 | 0.871 | 27.815 | 0.450 |
| xgboost | baseline | vote_1_of_2 | 2.000 | 0.903 | 21.821 | 1.756 |
| xgboost | baseline | vote_1_of_2 | 5.000 | 0.935 | 18.448 | 3.859 |
| xgboost | baseline | vote_1_of_2 | 10.000 | 0.935 | 20.241 | 8.008 |
| xgboost | baseline | vote_2_of_2 | 1.000 | 0.839 | 22.923 | 1.333 |
| xgboost | baseline | vote_2_of_2 | 2.000 | 0.903 | 20.679 | 2.393 |
| xgboost | baseline | vote_2_of_2 | 5.000 | 0.968 | 20.667 | 5.058 |
| xgboost | baseline | vote_2_of_2 | 10.000 | 0.968 | 19.200 | 6.846 |
| xgboost | baseline | vote_2_of_3 | 1.000 | 0.806 | 22.000 | 0.878 |
| xgboost | baseline | vote_2_of_3 | 2.000 | 0.903 | 20.821 | 2.093 |
| xgboost | baseline | vote_2_of_3 | 5.000 | 0.968 | 19.733 | 4.347 |
| xgboost | baseline | vote_2_of_3 | 10.000 | 0.935 | 19.690 | 5.829 |
| xgboost | baseline | vote_3_of_5 | 1.000 | 0.839 | 23.154 | 1.338 |
| xgboost | baseline | vote_3_of_5 | 2.000 | 0.968 | 21.133 | 1.857 |
| xgboost | baseline | vote_3_of_5 | 5.000 | 0.968 | 18.667 | 3.174 |
| xgboost | baseline | vote_3_of_5 | 10.000 | 0.968 | 18.667 | 3.174 |
| xgboost | context | average_1 | 1.000 | 0.613 | 27.737 | 0.444 |
| xgboost | context | average_1 | 2.000 | 0.710 | 23.000 | 0.840 |
| xgboost | context | average_1 | 5.000 | 0.806 | 18.960 | 2.982 |
| xgboost | context | average_1 | 10.000 | 0.774 | 18.750 | 3.158 |
| xgboost | quality_exclude | average_1 | 1.000 | 0.258 | 18.125 | 0.134 |
| xgboost | quality_exclude | average_1 | 2.000 | 0.387 | 32.167 | 0.664 |
| xgboost | quality_exclude | average_1 | 5.000 | 0.613 | 21.737 | 1.911 |
| xgboost | quality_exclude | average_1 | 10.000 | 0.581 | 18.611 | 11.889 |
| xgboost | quality_features | average_1 | 1.000 | 0.806 | 27.200 | 0.701 |
| xgboost | quality_features | average_1 | 2.000 | 0.871 | 25.778 | 1.932 |
| xgboost | quality_features | average_1 | 5.000 | 0.903 | 21.607 | 4.341 |
| xgboost | quality_features | average_1 | 10.000 | 0.903 | 24.607 | 8.115 |

## within_patient_edf pooled operating points

| model | variant | rule | budget | sensitivity | latency_mean_s | false_alarms_per_hour |
| --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | baseline | average_1 | 1.000 | 0.968 | 21.667 | 0.352 |
| logistic_regression | baseline | average_1 | 2.000 | 0.968 | 21.200 | 0.407 |
| logistic_regression | baseline | average_1 | 5.000 | 0.968 | 20.667 | 0.461 |
| logistic_regression | baseline | average_1 | 10.000 | 0.968 | 20.000 | 0.867 |
| logistic_regression | baseline | average_2 | 1.000 | 0.935 | 24.138 | 0.136 |
| logistic_regression | baseline | average_2 | 2.000 | 0.935 | 22.414 | 0.271 |
| logistic_regression | baseline | average_2 | 5.000 | 0.935 | 21.103 | 0.678 |
| logistic_regression | baseline | average_2 | 10.000 | 0.935 | 21.103 | 0.678 |
| logistic_regression | baseline | average_3 | 1.000 | 0.871 | 23.037 | 0.108 |
| logistic_regression | baseline | average_3 | 2.000 | 0.903 | 22.750 | 0.136 |
| logistic_regression | baseline | average_3 | 5.000 | 0.903 | 22.750 | 0.136 |
| logistic_regression | baseline | average_3 | 10.000 | 0.903 | 22.750 | 0.136 |
| logistic_regression | baseline | average_5 | 1.000 | 0.903 | 26.607 | 0.054 |
| logistic_regression | baseline | average_5 | 2.000 | 0.903 | 26.607 | 0.054 |
| logistic_regression | baseline | average_5 | 5.000 | 0.903 | 26.607 | 0.054 |
| logistic_regression | baseline | average_5 | 10.000 | 0.903 | 26.607 | 0.054 |
| logistic_regression | baseline | hysteresis | 1.000 | 0.968 | 21.667 | 0.352 |
| logistic_regression | baseline | hysteresis | 2.000 | 0.968 | 21.200 | 0.407 |
| logistic_regression | baseline | hysteresis | 5.000 | 0.968 | 20.667 | 0.461 |
| logistic_regression | baseline | hysteresis | 10.000 | 0.968 | 20.000 | 0.867 |
| logistic_regression | baseline | vote_1_of_2 | 1.000 | 0.968 | 21.667 | 0.352 |
| logistic_regression | baseline | vote_1_of_2 | 2.000 | 0.968 | 21.200 | 0.407 |
| logistic_regression | baseline | vote_1_of_2 | 5.000 | 0.968 | 20.667 | 0.461 |
| logistic_regression | baseline | vote_1_of_2 | 10.000 | 0.968 | 20.000 | 0.867 |
| logistic_regression | baseline | vote_2_of_2 | 1.000 | 0.839 | 22.346 | 0.136 |
| logistic_regression | baseline | vote_2_of_2 | 2.000 | 0.871 | 20.148 | 0.271 |
| logistic_regression | baseline | vote_2_of_2 | 5.000 | 0.871 | 19.185 | 0.596 |
| logistic_regression | baseline | vote_2_of_2 | 10.000 | 0.871 | 19.185 | 0.596 |
| logistic_regression | baseline | vote_2_of_3 | 1.000 | 0.839 | 24.731 | 0.163 |
| logistic_regression | baseline | vote_2_of_3 | 2.000 | 0.871 | 23.926 | 0.271 |
| logistic_regression | baseline | vote_2_of_3 | 5.000 | 0.871 | 22.815 | 0.651 |
| logistic_regression | baseline | vote_2_of_3 | 10.000 | 0.871 | 22.815 | 0.651 |
| logistic_regression | baseline | vote_3_of_5 | 1.000 | 0.968 | 21.200 | 0.027 |
| logistic_regression | baseline | vote_3_of_5 | 2.000 | 0.968 | 20.400 | 0.081 |
| logistic_regression | baseline | vote_3_of_5 | 5.000 | 0.968 | 20.400 | 0.081 |
| logistic_regression | baseline | vote_3_of_5 | 10.000 | 0.968 | 20.400 | 0.081 |
| logistic_regression | context | average_1 | 1.000 | 0.903 | 18.214 | 0.298 |
| logistic_regression | context | average_1 | 2.000 | 0.903 | 17.786 | 0.352 |
| logistic_regression | context | average_1 | 5.000 | 0.903 | 17.571 | 0.867 |
| logistic_regression | context | average_1 | 10.000 | 0.903 | 17.571 | 0.867 |
| logistic_regression | quality_exclude | average_1 | 1.000 | 0.419 | 15.000 | 0.434 |
| logistic_regression | quality_exclude | average_1 | 2.000 | 0.548 | 9.471 | 0.976 |
| logistic_regression | quality_exclude | average_1 | 5.000 | 0.581 | 9.556 | 2.846 |
| logistic_regression | quality_exclude | average_1 | 10.000 | 0.613 | 11.421 | 6.044 |
| logistic_regression | quality_features | average_1 | 1.000 | 0.935 | 21.241 | 0.298 |
| logistic_regression | quality_features | average_1 | 2.000 | 0.935 | 21.172 | 0.407 |
| logistic_regression | quality_features | average_1 | 5.000 | 0.935 | 20.276 | 0.461 |
| logistic_regression | quality_features | average_1 | 10.000 | 0.935 | 19.448 | 0.678 |
| random_forest | baseline | average_1 | 1.000 | 0.871 | 25.852 | 0.027 |
| random_forest | baseline | average_1 | 2.000 | 0.871 | 25.852 | 0.027 |
| random_forest | baseline | average_1 | 5.000 | 0.871 | 25.852 | 0.027 |
| random_forest | baseline | average_1 | 10.000 | 0.871 | 24.519 | 0.217 |
| random_forest | baseline | average_2 | 1.000 | 0.871 | 27.407 | 0.054 |
| random_forest | baseline | average_2 | 2.000 | 0.871 | 27.407 | 0.054 |
| random_forest | baseline | average_2 | 5.000 | 0.871 | 27.407 | 0.054 |
| random_forest | baseline | average_2 | 10.000 | 0.871 | 26.074 | 0.136 |
| random_forest | baseline | average_3 | 1.000 | 0.871 | 27.407 | 0.054 |
| random_forest | baseline | average_3 | 2.000 | 0.871 | 27.407 | 0.054 |
| random_forest | baseline | average_3 | 5.000 | 0.871 | 27.407 | 0.054 |
| random_forest | baseline | average_3 | 10.000 | 0.871 | 25.259 | 0.569 |
| random_forest | baseline | average_5 | 1.000 | 0.935 | 28.759 | 0.054 |
| random_forest | baseline | average_5 | 2.000 | 0.935 | 28.759 | 0.054 |
| random_forest | baseline | average_5 | 5.000 | 0.935 | 28.138 | 0.054 |
| random_forest | baseline | average_5 | 10.000 | 0.935 | 26.828 | 0.542 |
| random_forest | baseline | hysteresis | 1.000 | 0.871 | 25.778 | 0.027 |
| random_forest | baseline | hysteresis | 2.000 | 0.871 | 25.778 | 0.027 |
| random_forest | baseline | hysteresis | 5.000 | 0.871 | 25.778 | 0.027 |
| random_forest | baseline | hysteresis | 10.000 | 0.871 | 24.444 | 0.217 |
| random_forest | baseline | vote_1_of_2 | 1.000 | 0.871 | 25.778 | 0.027 |
| random_forest | baseline | vote_1_of_2 | 2.000 | 0.871 | 25.778 | 0.027 |
| random_forest | baseline | vote_1_of_2 | 5.000 | 0.871 | 25.778 | 0.027 |
| random_forest | baseline | vote_1_of_2 | 10.000 | 0.871 | 24.444 | 0.244 |
| random_forest | baseline | vote_2_of_2 | 1.000 | 0.935 | 30.276 | 0.027 |
| random_forest | baseline | vote_2_of_2 | 2.000 | 0.935 | 28.345 | 0.054 |
| random_forest | baseline | vote_2_of_2 | 5.000 | 0.935 | 28.345 | 0.136 |
| random_forest | baseline | vote_2_of_2 | 10.000 | 0.935 | 27.172 | 0.542 |
| random_forest | baseline | vote_2_of_3 | 1.000 | 0.935 | 30.345 | 0.054 |
| random_forest | baseline | vote_2_of_3 | 2.000 | 0.935 | 30.345 | 0.054 |
| random_forest | baseline | vote_2_of_3 | 5.000 | 0.935 | 28.345 | 0.163 |
| random_forest | baseline | vote_2_of_3 | 10.000 | 0.935 | 27.103 | 0.542 |
| random_forest | baseline | vote_3_of_5 | 1.000 | 0.935 | 29.931 | 0.054 |
| random_forest | baseline | vote_3_of_5 | 2.000 | 0.935 | 29.931 | 0.054 |
| random_forest | baseline | vote_3_of_5 | 5.000 | 0.935 | 27.862 | 0.244 |
| random_forest | baseline | vote_3_of_5 | 10.000 | 0.935 | 26.414 | 0.569 |
| random_forest | quality_exclude | average_1 | 1.000 | 0.548 | 11.000 | 0.461 |
| random_forest | quality_exclude | average_1 | 2.000 | 0.613 | 10.526 | 0.759 |
| random_forest | quality_exclude | average_1 | 5.000 | 0.645 | 6.950 | 1.952 |
| random_forest | quality_exclude | average_1 | 10.000 | 0.677 | 11.810 | 3.632 |
| svm_rbf | baseline | average_1 | 1.000 | 0.935 | 24.759 | 0.488 |
| svm_rbf | baseline | average_1 | 2.000 | 0.935 | 19.931 | 0.705 |
| svm_rbf | baseline | average_1 | 5.000 | 0.968 | 18.800 | 1.057 |
| svm_rbf | baseline | average_1 | 10.000 | 0.968 | 18.400 | 1.166 |
| svm_rbf | baseline | average_2 | 1.000 | 0.935 | 21.586 | 0.379 |
| svm_rbf | baseline | average_2 | 2.000 | 0.968 | 20.533 | 0.569 |
| svm_rbf | baseline | average_2 | 5.000 | 0.968 | 19.800 | 0.894 |
| svm_rbf | baseline | average_2 | 10.000 | 0.968 | 19.733 | 0.922 |
| svm_rbf | baseline | average_3 | 1.000 | 0.968 | 23.300 | 0.190 |
| svm_rbf | baseline | average_3 | 2.000 | 1.000 | 21.806 | 0.217 |
| svm_rbf | baseline | average_3 | 5.000 | 1.000 | 21.613 | 0.407 |
| svm_rbf | baseline | average_3 | 10.000 | 1.000 | 21.613 | 0.407 |
| svm_rbf | baseline | average_5 | 1.000 | 1.000 | 27.419 | 0.136 |
| svm_rbf | baseline | average_5 | 2.000 | 1.000 | 26.645 | 0.217 |
| svm_rbf | baseline | average_5 | 5.000 | 1.000 | 26.581 | 0.217 |
| svm_rbf | baseline | average_5 | 10.000 | 1.000 | 26.581 | 0.217 |
| svm_rbf | baseline | hysteresis | 1.000 | 0.935 | 24.759 | 0.488 |
| svm_rbf | baseline | hysteresis | 2.000 | 0.935 | 19.931 | 0.705 |
| svm_rbf | baseline | hysteresis | 5.000 | 0.968 | 18.800 | 1.057 |
| svm_rbf | baseline | hysteresis | 10.000 | 0.968 | 18.400 | 1.166 |
| svm_rbf | baseline | vote_1_of_2 | 1.000 | 0.935 | 24.759 | 0.488 |
| svm_rbf | baseline | vote_1_of_2 | 2.000 | 0.935 | 19.931 | 0.705 |
| svm_rbf | baseline | vote_1_of_2 | 5.000 | 0.968 | 18.800 | 1.057 |
| svm_rbf | baseline | vote_1_of_2 | 10.000 | 0.968 | 18.400 | 1.166 |
| svm_rbf | baseline | vote_2_of_2 | 1.000 | 0.968 | 23.867 | 0.461 |
| svm_rbf | baseline | vote_2_of_2 | 2.000 | 0.968 | 23.667 | 0.515 |
| svm_rbf | baseline | vote_2_of_2 | 5.000 | 1.000 | 23.484 | 0.678 |
| svm_rbf | baseline | vote_2_of_2 | 10.000 | 1.000 | 23.355 | 0.813 |
| svm_rbf | baseline | vote_2_of_3 | 1.000 | 1.000 | 21.871 | 0.407 |
| svm_rbf | baseline | vote_2_of_3 | 2.000 | 1.000 | 21.677 | 0.515 |
| svm_rbf | baseline | vote_2_of_3 | 5.000 | 1.000 | 21.419 | 0.623 |
| svm_rbf | baseline | vote_2_of_3 | 10.000 | 1.000 | 21.226 | 0.759 |
| svm_rbf | baseline | vote_3_of_5 | 1.000 | 0.968 | 27.800 | 0.244 |
| svm_rbf | baseline | vote_3_of_5 | 2.000 | 1.000 | 27.677 | 0.244 |
| svm_rbf | baseline | vote_3_of_5 | 5.000 | 1.000 | 26.774 | 0.379 |
| svm_rbf | baseline | vote_3_of_5 | 10.000 | 1.000 | 26.774 | 0.379 |
| svm_rbf | quality_exclude | average_1 | 1.000 | 0.581 | 25.611 | 0.678 |
| svm_rbf | quality_exclude | average_1 | 2.000 | 0.613 | 22.632 | 0.976 |
| svm_rbf | quality_exclude | average_1 | 5.000 | 0.677 | 19.952 | 1.816 |
| svm_rbf | quality_exclude | average_1 | 10.000 | 0.742 | 16.217 | 3.280 |
| xgboost | baseline | average_1 | 1.000 | 0.968 | 21.733 | 0.081 |
| xgboost | baseline | average_1 | 2.000 | 0.968 | 21.333 | 0.081 |
| xgboost | baseline | average_1 | 5.000 | 0.968 | 20.133 | 0.244 |
| xgboost | baseline | average_1 | 10.000 | 0.968 | 19.667 | 0.434 |
| xgboost | baseline | average_2 | 1.000 | 0.903 | 22.679 | 0.081 |
| xgboost | baseline | average_2 | 2.000 | 0.903 | 22.179 | 0.081 |
| xgboost | baseline | average_2 | 5.000 | 0.903 | 21.179 | 0.217 |
| xgboost | baseline | average_2 | 10.000 | 0.935 | 20.069 | 0.407 |
| xgboost | baseline | average_3 | 1.000 | 0.935 | 25.172 | 0.108 |
| xgboost | baseline | average_3 | 2.000 | 0.935 | 24.690 | 0.108 |
| xgboost | baseline | average_3 | 5.000 | 0.935 | 22.966 | 0.325 |
| xgboost | baseline | average_3 | 10.000 | 0.935 | 22.414 | 0.461 |
| xgboost | baseline | average_5 | 1.000 | 0.935 | 23.828 | 0.081 |
| xgboost | baseline | average_5 | 2.000 | 0.935 | 23.828 | 0.081 |
| xgboost | baseline | average_5 | 5.000 | 0.935 | 21.966 | 0.298 |
| xgboost | baseline | average_5 | 10.000 | 0.935 | 20.931 | 0.488 |
| xgboost | baseline | hysteresis | 1.000 | 0.968 | 21.733 | 0.081 |
| xgboost | baseline | hysteresis | 2.000 | 0.968 | 21.333 | 0.081 |
| xgboost | baseline | hysteresis | 5.000 | 0.968 | 20.133 | 0.244 |
| xgboost | baseline | hysteresis | 10.000 | 0.968 | 19.667 | 0.434 |
| xgboost | baseline | vote_1_of_2 | 1.000 | 0.968 | 21.733 | 0.081 |
| xgboost | baseline | vote_1_of_2 | 2.000 | 0.968 | 21.333 | 0.081 |
| xgboost | baseline | vote_1_of_2 | 5.000 | 0.968 | 20.133 | 0.244 |
| xgboost | baseline | vote_1_of_2 | 10.000 | 0.968 | 19.667 | 0.434 |
| xgboost | baseline | vote_2_of_2 | 1.000 | 0.871 | 24.407 | 0.054 |
| xgboost | baseline | vote_2_of_2 | 2.000 | 0.903 | 22.429 | 0.379 |
| xgboost | baseline | vote_2_of_2 | 5.000 | 0.903 | 22.357 | 0.407 |
| xgboost | baseline | vote_2_of_2 | 10.000 | 0.903 | 22.357 | 0.407 |
| xgboost | baseline | vote_2_of_3 | 1.000 | 0.871 | 23.815 | 0.081 |
| xgboost | baseline | vote_2_of_3 | 2.000 | 0.871 | 22.481 | 0.352 |
| xgboost | baseline | vote_2_of_3 | 5.000 | 0.903 | 21.143 | 0.407 |
| xgboost | baseline | vote_2_of_3 | 10.000 | 0.903 | 21.143 | 0.407 |
| xgboost | baseline | vote_3_of_5 | 1.000 | 0.903 | 21.821 | 0.108 |
| xgboost | baseline | vote_3_of_5 | 2.000 | 0.903 | 21.179 | 0.136 |
| xgboost | baseline | vote_3_of_5 | 5.000 | 0.903 | 21.179 | 0.136 |
| xgboost | baseline | vote_3_of_5 | 10.000 | 0.903 | 21.179 | 0.136 |
| xgboost | context | average_1 | 1.000 | 0.903 | 23.464 | 0.163 |
| xgboost | context | average_1 | 2.000 | 0.903 | 23.179 | 0.163 |
| xgboost | context | average_1 | 5.000 | 0.903 | 22.893 | 0.271 |
| xgboost | context | average_1 | 10.000 | 0.903 | 22.893 | 0.271 |
| xgboost | quality_exclude | average_1 | 1.000 | 0.677 | 13.238 | 0.840 |
| xgboost | quality_exclude | average_1 | 2.000 | 0.677 | 12.190 | 1.003 |
| xgboost | quality_exclude | average_1 | 5.000 | 0.742 | 9.957 | 2.006 |
| xgboost | quality_exclude | average_1 | 10.000 | 0.774 | 14.750 | 2.087 |
| xgboost | quality_features | average_1 | 1.000 | 0.968 | 21.067 | 0.108 |
| xgboost | quality_features | average_1 | 2.000 | 0.968 | 20.333 | 0.163 |
| xgboost | quality_features | average_1 | 5.000 | 0.968 | 19.533 | 0.488 |
| xgboost | quality_features | average_1 | 10.000 | 0.968 | 19.533 | 0.542 |

## Patient inspection at budget 5

The highest LOPO baseline XGBoost false-alarm rate is **chb08**.

| patient | sensitivity | latency_mean_s | false_alarms_per_hour |
| --- | --- | --- | --- |
| chb01 | 0.714 | 26.400 | 1.212 |
| chb03 | 1.000 | 15.714 | 6.704 |
| chb05 | 1.000 | 23.800 | 6.770 |
| chb08 | 1.000 | 31.200 | 11.594 |
| chb10 | 1.000 | 10.000 | 0.501 |

## Phase 7 candidate

Explore **xgboost / baseline / vote_3_of_5** at the 5/hour training budget. It achieves held-out sensitivity 0.968, mean latency 18.667 s and 3.174 false alarms/hour. This choice uses the pooled LOPO results for comparison and needs independent validation.

### Candidate by patient

| patient | sensitivity | latency_mean_s | false_alarms_per_hour |
| --- | --- | --- | --- |
| chb01 | 0.857 | 26.167 | 1.039 |
| chb03 | 1.000 | 22.000 | 2.481 |
| chb05 | 1.000 | 21.000 | 4.711 |
| chb08 | 1.000 | 18.800 | 1.367 |
| chb10 | 1.000 | 7.143 | 4.950 |

## Fraction of windows flagged

| patient | quality_flat | quality_amplitude | quality_mains |
| --- | --- | --- | --- |
| chb01 | 0.000 | 0.333 | 0.000 |
| chb03 | 0.000 | 0.335 | 0.000 |
| chb05 | 0.000 | 0.378 | 0.000 |
| chb08 | 0.000 | 0.357 | 0.000 |
| chb10 | 0.000 | 0.254 | 0.000 |

Per-patient results for every rule, variant and budget are in [operating_points.csv](operating_points.csv). Fold thresholds and training rates are in [operating_folds.csv](operating_folds.csv). Fixed-threshold curves are in [event_curves.csv](event_curves.csv).

## Inspection of baseline XGBoost alarm locations

| patient | false_alarms | in_seizure_free_files |
| --- | --- | --- |
| chb08 | 229 | 147 |
| chb10 | 25 | 17 |

The plotted chb08 recording contains repeated false alarms across the recording. Individual timestamps and scores are in [inspection_alarm_locations.csv](inspection_alarm_locations.csv).
