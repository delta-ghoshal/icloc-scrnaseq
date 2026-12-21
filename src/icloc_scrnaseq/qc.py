"""Pure functions (wherever possible) for the quality control of sequencing data."""

from typing import Literal, get_args

import numpy as np
import pandas as pd
from scipy.stats import median_abs_deviation


def mad_thresholds(values: pd.Series, nmads: float) -> tuple[float, float]:
    """
    Return lower/upper thresholds for a value series based on MADs.

    Thresholds `nmads` median absolute deviations (MADs) below and above the median
    of `values`.


    Parameters
    ----------
    values : pd.Series
        The values to calculate thresholds for. NaN values are ignored.
    nmads : float
        The number of MADs to use for thresholding. Must be > 0.

    Returns
    -------
    tuple[float, float]
        The lower and upper thresholds.

    Raises
    ------
    ValueError
        - if `nmads` is not finite and > 0
        - if `values` has no non-NaN values
        - if the MAD is zero (cannot compute thresholds)
    """
    if nmads <= 0 or not np.isfinite(nmads):
        raise ValueError(f"nmads must be finite and >0, got {nmads}")

    if values.dropna().empty:
        raise ValueError("values must have at least one non-NaN value")

    mad = float(median_abs_deviation(values, nan_policy="omit"))
    if mad == 0:
        raise ValueError("MAD is zero, cannot compute thresholds")

    median_val = float(np.nanmedian(values))
    num_threshes = nmads * mad

    return median_val - num_threshes, median_val + num_threshes


Side = Literal["both", "upper"]
_SIDES = get_args(Side)


def is_outlier(
    values: pd.Series,
    nmads: float,
    side: Side = "both",
) -> pd.Series:
    """Flag the cells beyond the MAD thresholds.

    Parameters
    ----------
    values : pd.Series
        The values to check for outliers.
    nmads : float
        The number of MADs to use for thresholding.
    side : Side, default "both"
        Which side of the thresholds to flag.

    Returns
    -------
    pd.Series
        A boolean series indicating which cells are outliers.

    Notes
    -----
    Comparisons are strict (must be greater than or less than the thresholds).
    NaN values are always flagged as True (outlier).
    """
    if side not in _SIDES:
        raise ValueError(f"side must be one of {_SIDES}, got {side!r}")

    lower_thresh, upper_thresh = mad_thresholds(values, nmads)

    nan_mask = values.isna()
    if side == "upper":
        return (values > upper_thresh) | nan_mask

    return (values < lower_thresh) | (values > upper_thresh) | nan_mask
