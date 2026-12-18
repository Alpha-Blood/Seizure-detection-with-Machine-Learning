"""Synthetic tests for patient and recording grouped splits."""

import pandas as pd

from eegseizure.splits import leave_one_patient_out, leave_one_recording_out


def test_leave_one_patient_out_has_disjoint_patient_groups() -> None:
    """Every patient appears in exactly one test fold and no train fold."""
    frame = pd.DataFrame({"patient": ["a", "a", "b", "b", "c"], "label": [0, 1, 0, 1, 0]})
    folds = leave_one_patient_out(frame, ["a", "b", "c"])
    assert len(folds) == 3
    for fold in folds:
        assert set(frame.iloc[fold.test_indices].patient) == {fold.name}
        assert fold.name not in set(frame.iloc[fold.train_indices].patient)


def test_secondary_split_holds_out_entire_seizure_recording() -> None:
    """All windows in a seizure-bearing EDF are kept out of its train fold."""
    frame = pd.DataFrame({
        "patient": ["a", "a", "a", "a", "b"],
        "file": ["a1.edf", "a1.edf", "a2.edf", "a3.edf", "b1.edf"],
        "label": [0, 1, 0, 1, 1],
    })
    folds = leave_one_recording_out(frame, "a")
    assert [fold.name for fold in folds] == ["a/a1.edf", "a/a3.edf"]
    for fold in folds:
        test_files = set(frame.iloc[fold.test_indices].file)
        train_files = set(frame.iloc[fold.train_indices].file)
        train_patients = set(frame.iloc[fold.train_indices].patient)
        assert len(test_files) == 1
        assert test_files.isdisjoint(train_files)
        assert train_patients == {"a"}
