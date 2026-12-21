"""Pure functions (wherever possible) for the quality control of sequencing data."""

from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import median_abs_deviation


def mad_thresholds(values: pd.Series, nmads: float) -> tuple[float, float]:
    """
    Return lower/upper thresholds for a value series based on MADs.

    Thresholds `nmads` median absolute deviations (MADs) below and above the median
    of `values`. NaN policy: omit


    Parameters
    ----------
    values : pd.Series
        The values to calculate thresholds for.
    nmads : float
        The number of MADs to use for thresholding. Must be > 0.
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


def is_outlier(
    values: pd.Series,
    nmads: float,
    side: Literal["both", "upper"] = "both",
) -> pd.Series:
    """Flag the cells beyond the MAD thresholds of `metric`.

    side:
    - "both" flags cells below and above the thresholds
    - "upper" flags only cells above the upper threshold.

    Note: nan values are always flagged as True (outlier)
    """
    lower_thresh, upper_thresh = mad_thresholds(values, nmads)
    if side == "upper":
        return values > upper_thresh
    return (values < lower_thresh) | (values > upper_thresh)
