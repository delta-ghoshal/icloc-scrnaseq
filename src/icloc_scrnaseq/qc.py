"""Pure functions (wherever possible) for the quality control of sequencing data."""

from typing import Literal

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
        The values to calculate thresholds for.
    nmads : float
        The number of MADs to use for thresholding. Must be > 0.
    NaN policy: omit
    """
    if nmads <= 0:
        raise ValueError(f"nmads must be >0, got {nmads}")

    if len(values) == 0:
        raise ValueError("values must not be empty")

    mad = float(median_abs_deviation(values, nan_policy="omit"))
    median_val = np.nanmedian(values)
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
