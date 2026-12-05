"""Demand-pattern profiling with the Syntetos-Boylan (SBC) classification.

Profiles use ONLY days `1 .. profile_end_day`. With the default of day 1773 that is the last day
before the first backtest origin, so the classification, and the sample drawn from it, cannot
leak information from evaluation periods.

Per series (all counted from the first sale up to `profile_end_day`):

- `first_sale_day`: first day with non-zero sales (missing if none in the window).
- `n_nonzero`: number of days with sales.
- `mean_sales`: mean daily sales from the first sale onwards.
- `adi`: average demand interval = days from first sale to `profile_end_day`, inclusive,
  divided by `n_nonzero`.
- `cv2`: squared coefficient of variation of the non-zero sale sizes (population variance).

Patterns: smooth (ADI < 1.32, CV² < 0.49), erratic (ADI < 1.32, CV² >= 0.49), intermittent
(ADI >= 1.32, CV² < 0.49), lumpy (both at or above the cut-offs). Series with fewer than two
sales in the window are "insufficient": their ADI and CV² are not meaningful and they are
excluded from sampling.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

ADI_CUTOFF = 1.32
CV2_CUTOFF = 0.49
MIN_NONZERO = 2
PATTERNS: tuple[str, ...] = ("smooth", "erratic", "intermittent", "lumpy", "insufficient")
PROFILE_ID_COLUMNS: tuple[str, ...] = ("id", "item_id", "dept_id", "cat_id", "store_id")


def classify(adi: NDArray[np.float64], cv2: NDArray[np.float64]) -> NDArray[np.str_]:
    """Map ADI and CV² arrays to SBC pattern names (NaN in either gives "insufficient")."""
    frequent = adi < ADI_CUTOFF
    stable = cv2 < CV2_CUTOFF
    labels = np.select(
        [frequent & stable, frequent & ~stable, ~frequent & stable],
        ["smooth", "erratic", "intermittent"],
        default="lumpy",
    )
    invalid = np.isnan(adi) | np.isnan(cv2)
    return np.where(invalid, "insufficient", labels)


def profile_values(
    values: NDArray[np.integer] | NDArray[np.floating], profile_end_day: int
) -> pd.DataFrame:
    """Profile a (series x day) array of daily sales, using only the first `profile_end_day` days.

    Missing days (NaN) are excluded: they count neither as sales nor as zero-demand days, so ADI
    and mean sales use observed days only. For complete data this is identical to the original
    definition. Returns one row per input row with `first_sale_day` (nullable Int16),
    `n_nonzero`, `mean_sales`, `adi`, `cv2` and `pattern`.
    """
    if values.ndim != 2:
        raise ValueError("values must be a 2-D (series x day) array")
    if profile_end_day < 1 or profile_end_day > values.shape[1]:
        raise ValueError(
            f"profile_end_day={profile_end_day} is outside the {values.shape[1]} available days"
        )
    window = values[:, :profile_end_day].astype(np.float64)
    observed = ~np.isnan(window)
    nonzero = observed & (np.nan_to_num(window) > 0)
    n_nonzero = nonzero.sum(axis=1)
    has_sale = n_nonzero > 0
    first_index = np.where(has_sale, nonzero.argmax(axis=1), profile_end_day)
    observed_cum = np.concatenate(
        [np.zeros((window.shape[0], 1)), np.cumsum(observed, axis=1)], axis=1
    )
    rows = np.arange(window.shape[0])
    active_days = observed_cum[:, -1] - observed_cum[rows, first_index]

    size_sum = np.nansum(window, axis=1)
    size_sq_sum = np.nansum(np.square(window), axis=1)
    enough = n_nonzero >= MIN_NONZERO
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_size = size_sum / n_nonzero
        variance = np.maximum(size_sq_sum / n_nonzero - np.square(mean_size), 0.0)
        cv2 = np.where(enough, variance / np.square(mean_size), np.nan)
        adi = np.where(enough, active_days / n_nonzero, np.nan)
        mean_sales = np.where(has_sale, size_sum / active_days, np.nan)

    first_sale_day = pd.arrays.IntegerArray((first_index + 1).astype(np.int16), mask=~has_sale)
    return pd.DataFrame(
        {
            "first_sale_day": first_sale_day,
            "n_nonzero": n_nonzero.astype(np.int32),
            "mean_sales": mean_sales,
            "adi": adi,
            "cv2": cv2,
            "pattern": pd.Categorical(classify(adi, cv2), categories=list(PATTERNS)),
        }
    )


def profile_chunk(
    chunk: pd.DataFrame, day_columns: Sequence[str], profile_end_day: int
) -> pd.DataFrame:
    """Profile one wide sales chunk; returns the id columns plus the profile columns."""
    values = chunk[list(day_columns[:profile_end_day])].to_numpy(dtype=np.int16)
    profile = profile_values(values, profile_end_day)
    ids = chunk[list(PROFILE_ID_COLUMNS)].astype("str").reset_index(drop=True)
    return pd.concat([ids, profile], axis=1)
