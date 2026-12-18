"""Patient- and recording-grouped evaluation fold builders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GroupFold:
    """Indices and descriptive group key for one leakage-safe fold."""

    name: str
    train_indices: np.ndarray
    test_indices: np.ndarray
    protocol: str = "grouped"


def leave_one_patient_out(data: pd.DataFrame,
                          patients: list[str] | None = None) -> list[GroupFold]:
    """Build folds with one complete patient held out from training."""
    if "patient" not in data.columns:
        raise ValueError("Data must contain a patient column")
    available = set(data["patient"].dropna().unique())
    ordered_patients = patients or sorted(available)
    missing = [patient for patient in ordered_patients if patient not in available]
    if missing:
        raise ValueError(f"Configured patients have no rows: {missing}")
    if len(ordered_patients) < 2:
        raise ValueError("Leave-one-patient-out requires at least two patients")
    folds = []
    patient_values = data["patient"].to_numpy()
    for patient in ordered_patients:
        test_mask = patient_values == patient
        folds.append(GroupFold(
            name=str(patient),
            train_indices=np.flatnonzero(~test_mask),
            test_indices=np.flatnonzero(test_mask),
            protocol="leave_one_patient_out",
        ))
    return folds


def leave_one_recording_out(data: pd.DataFrame, patient: str,
                            label_column: str = "label") -> list[GroupFold]:
    """Build secondary folds holding out each seizure-bearing EDF for one patient.

    Training uses only that patient's other recordings. The held-out EDF is excluded
    from training and all its windows are tested, preventing within-record leakage.
    """
    required = {"patient", "file", label_column}
    if not required.issubset(data.columns):
        raise ValueError(f"Data must include columns: {sorted(required)}")
    patient_mask = data["patient"].to_numpy() == patient
    if not patient_mask.any():
        raise ValueError(f"Patient {patient!r} has no rows")
    patient_data = data.loc[patient_mask]
    seizure_files = patient_data.loc[patient_data[label_column].astype(bool), "file"].drop_duplicates()
    files = data["file"].to_numpy()
    patient_values = data["patient"].to_numpy()
    folds = []
    for filename in seizure_files:
        test_mask = (patient_values == patient) & (files == filename)
        train_mask = patient_values == patient
        train_mask &= ~test_mask
        if not train_mask.any():
            raise ValueError(f"No training data remains when holding out {patient}/{filename}")
        folds.append(GroupFold(
            name=f"{patient}/{filename}",
            train_indices=np.flatnonzero(train_mask),
            test_indices=np.flatnonzero(test_mask),
            protocol="leave_one_seizure_recording_out",
        ))
    return folds
