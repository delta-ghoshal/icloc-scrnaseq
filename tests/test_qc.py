import numpy as np
import pandas as pd
import pytest

from icloc_scrnaseq.qc import Side, is_outlier, mad_thresholds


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


@pytest.mark.parametrize(
    ("values", "nmads", "side", "expected"),
    [
        ([1, 2, 3, 4, 100], 5, "both", [False, False, False, False, True]),
        ([-100, 2, 3, 4, 5], 5, "both", [True, False, False, False, False]),
        ([-100, 2, 3, 4, 5], 5, "upper", [False, False, False, False, False]),
        ([1, 2, 3, 4, 100], 5, "upper", [False, False, False, False, True]),
        ([1, 2, 3, 4, 5], 1, "both", [True, False, False, False, True]),
        ([1, 2, 3, 4, 5], 1, "upper", [False, False, False, False, True]),
        (
            [1, 2, 3, 4, 100, np.nan],
            5,
            "both",
            [False, False, False, False, True, True],
        ),
        (
            [1, 2, 3, 4, 100, np.nan],
            5,
            "upper",
            [False, False, False, False, True, True],
        ),
    ],
    ids=[
        "high flagged",
        "low flagged",
        "lower ignored",
        "upper still flagged",
        "boundary-strict-both",
        "boundary-strict-upper",
        "nan-flagged-both",
        "nan-flagged-upper",
    ],
)
def test_is_outlier_flags_correctly(
    values: list[float], nmads: float, side: Side, expected: list[bool]
) -> None:
    """Confirm that is_outlier flags the correct cells"""
    result = is_outlier(pd.Series(values, dtype=float), nmads, side)
    assert result.tolist() == expected
    assert result.dtype == bool


@pytest.mark.parametrize(
    "side", ["lower", "Both", ""], ids=["lower", "wrong-case", "empty"]
)
def test_is_outlier_rejects_bad_side(side: str) -> None:
    """Confirm that is_outlier rejects invalid side values that aren't in the Literal"""
    with pytest.raises(ValueError, match="side"):
        is_outlier(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]), 1, side)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("side", ["both", "upper"])
def test_is_outlier_preserves_index_and_input(side: Side) -> None:
    """Only testing this because it is possible we accidentally modify the input series
    in the future. This test ensures that we don't."""
    values = pd.Series([1.0, 2.0, 3.0, 4.0, 100.0], index=["a", "b", "c", "d", "e"])
    original = values.copy()
    result = is_outlier(values, 5, side)
    pd.testing.assert_index_equal(result.index, values.index)
    pd.testing.assert_series_equal(values, original)
