import numpy as np
import pandas as pd
import pytest

from icloc_scrnaseq.qc import mad_thresholds


@pytest.mark.skip(reason="will re-implement later")
def test_mad_thresholds() -> None:
    """Confirm that mad_thresholds returns the correct thresholds"""
    assert mad_thresholds(pd.Series([1, 2, 3, 4, 5]), 1) == (2.0, 4.0)


@pytest.mark.parametrize(
    ("values", "nmads", "match"),
    [
        ([1, 2, 3, 4, 5], -1, ">0"),
        ([1, 2, 3, 4, 5], 0, ">0"),
        ([], 1, "non-NaN"),
        ([np.nan, np.nan], 1, "non-NaN"),
        ([1, 2, 3], np.nan, "must be finite"),
        ([1, 2, 3], np.inf, "must be finite"),
    ],
    ids=[
        "negative nmad",
        "zero nmad",
        "empty series",
        "all nan series",
        "nan nmad",
        "inf nmad",
    ],
)
def test_mad_threshold_rejects_bad_inputs(
    values: list[float], nmads: float, match: str
) -> None:
    """Confirm inputs are checked properly"""
    with pytest.raises(ValueError, match=match):
        mad_thresholds(pd.Series(values, dtype=float), nmads)
