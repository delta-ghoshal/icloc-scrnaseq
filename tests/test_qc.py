import numpy as np
import pandas as pd
import pytest

from icloc_scrnaseq.qc import mad_thresholds


@pytest.mark.parametrize(
    ("values", "nmads", "expected"),
    [
        ([1, 2, 3, 4, 5], 1, (2.0, 4.0)),
        ([1, 2, 3, 4, 1000], 1, (2.0, 4.0)),
        ([0, 0, 0, 0.5, 3, 8], 1, (0, 0.5)),
        ([1, 2, 3, 4, 5, np.nan], 1, (2.0, 4.0)),
        ([1, 2, 3, 4, 5], 1.5, (1.5, 4.5)),
    ],
    ids=[
        "regular",
        "robust to extreme",
        "nearly majority equal values",
        "nan omitted",
        "float nmads",
    ],
)
def test_mad_threshold_values(
    values: list[float], nmads: float, expected: tuple[float, float]
) -> None:
    """Confirm that mad_thresholds returns the correct thresholds"""

    lower, upper = mad_thresholds(pd.Series(values, dtype=float), nmads)
    assert (lower, upper) == pytest.approx(expected)
    assert type(lower) is float
    assert type(upper) is float


@pytest.mark.parametrize(
    ("values", "nmads", "match"),
    [
        ([1, 2, 3, 4, 5], -1, ">0"),
        ([1, 2, 3, 4, 5], 0, ">0"),
        ([], 1, "non-NaN"),
        ([np.nan, np.nan], 1, "non-NaN"),
        ([1, 2, 3], np.nan, "must be finite"),
        ([1, 2, 3], np.inf, "must be finite"),
        ([1, 1, 1, 1, 1], 1, "MAD is zero"),
        ([0, 0, 0, 0, 0.5, 3, 8], 1, "MAD is zero"),
    ],
    ids=[
        "negative nmad",
        "zero nmad",
        "empty series",
        "all nan series",
        "nan nmad",
        "inf nmad",
        "zero mad due to all constant values",
        "zero mad due to majority equal values",
    ],
)
def test_mad_threshold_rejects_bad_inputs(
    values: list[float], nmads: float, match: str
) -> None:
    """Confirm inputs are checked properly"""
    with pytest.raises(ValueError, match=match):
        mad_thresholds(pd.Series(values, dtype=float), nmads)
