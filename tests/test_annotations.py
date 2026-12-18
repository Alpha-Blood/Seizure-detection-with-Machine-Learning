"""Tests for summary parsing without external recordings."""

import pytest

from eegseizure.data.annotations import parse_summary_text


def test_parse_seizure_free_and_legacy_intervals() -> None:
    """Parse seizure-free files and unnumbered single seizure fields."""
    text = """File Name: chb01_01.edf
Number of Seizures in File: 0
File Name: chb01_02.edf
Number of Seizures in File: 1
Seizure Start Time: 100 seconds
Seizure End Time: 120 seconds
"""
    result = parse_summary_text(text, "chb01")
    assert len(result) == 2
    assert result.iloc[0].seizure_start_s != result.iloc[0].seizure_start_s
    assert result.iloc[1].seizure_start_s == 100


def test_parse_numbered_intervals_and_reject_bad_count() -> None:
    """Parse numbered variants and reject inconsistent summary metadata."""
    text = """File Name: chb03_01.edf
Number of Seizures in File: 2
Seizure 1 Start Time: 10 seconds
Seizure 1 End Time: 12 seconds
Seizure 2 Start Time: 30 seconds
Seizure 2 End Time: 35 seconds
"""
    result = parse_summary_text(text, "chb03")
    assert list(result.seizure_start_s) == [10, 30]
    with pytest.raises(ValueError):
        parse_summary_text(text.replace("Number of Seizures in File: 2", "Number of Seizures in File: 1"), "chb03")
