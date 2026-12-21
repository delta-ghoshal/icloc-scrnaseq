"""Pure functions (wherever possible) for the quality control of sequencing data."""

import numpy as np
import pandas as pd
from scipy.stats import median_abs_deviation


def mad_thresholds(values: pd.Series, nmads: float) -> tuple[float, float]:
    """
    Return lower/upper thresholds for a value series based on MADs.

    Thresholds `nmads` median absolute deviations (MADs) below and above the median
    of `values`.
    """
    mad: float = median_abs_deviation(values)
    median_val: float = np.median(values)
    num_threshes: float = nmads * mad

    return median_val - num_threshes, median_val + num_threshes
