"""Synthetic checks for nested tuning and saved model bundles."""

import numpy as np
import pytest

from eegseizure.config import load_config
from eegseizure.phase5 import _decisions, _select_candidate, run_model_search


def test_candidate_selection_excludes_outer_patient() -> None:
    """Only inner validation scores determine each outer selection."""
    scores = {
        (0, "a", "b"): 0.7, (0, "a", "c"): 0.5,
        (1, "a", "b"): 0.6, (1, "a", "c"): 0.6,
    }
    assert _select_candidate(scores, 2, "a", ["a", "b", "c"]) == 0
    assert _decisions("svm_rbf", np.array([-1.0, 0.2])).tolist() == [0, 1]


@pytest.mark.parametrize("name", ["logistic_regression", "svm_rbf"])
def test_nested_search_on_synthetic_patients(tmp_path, name: str) -> None:
    """A small grouped search writes scores and a final model bundle."""
    config = load_config()
    config["models"]["logistic_regression"]["max_iter"] = 100
    patients = ["a", "b", "c"]
    patient_values = np.repeat(patients, 12)
    y = np.tile([0, 0, 0, 1], 9).astype(np.uint8)
    x = np.column_stack([y + np.arange(len(y)) / 1000, np.arange(len(y)) % 3])
    result = run_model_search(name, x, y, patient_values, patients,
                              ["one", "two"], config, tmp_path / "cache", tmp_path / "models")
    assert set(result["oof"]) == set(patients)
    assert all(len(scores) == 12 for scores in result["oof"].values())
    assert len(result["selection"]["outer"]) == 3
    assert (tmp_path / "models" / f"{name}.joblib").is_file()
