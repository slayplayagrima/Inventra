"""Availability flags: pre-launch, unpriced and probable stockout days.

M5 has no inventory data, so a zero can mean "no demand" or "nothing on the shelf". These flags
mark days where a zero is likely NOT a demand signal. They never change `sales`.

- `is_prelaunch`: before the series' first non-zero sale (a series that never sells is
  pre-launch on every day).
- `is_unpriced`: `sell_price` is missing for that week.
- `is_probable_stockout`: every day of a post-launch run of zero sales of length L >=
  `stockout_min_run`, when p, the share of days with sales in the `rate_window_days`
  immediately BEFORE the run starts (post-launch days only), makes the run implausible:
  (1 - p) ** L < `stockout_prob_threshold`. A run with no prior post-launch day, or with p == 0,
  is not flagged. This is a heuristic with no ground truth.
- `is_unavailable`: any of the three, or a missing day (NaN sales in an imported dataset).

Missing days are never treated as zero demand: they break zero runs (so they can neither create
nor lengthen a probable-stockout run), and the selling-rate window counts observed days only.

LEAKAGE WARNING: the stockout flag looks at the length of a whole zero run, including days after
any forecast origin that falls inside the run. It may ONLY be used to mask evaluation targets
and training rows, NEVER as a model feature. Step 3 enforces this.
"""

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from inventra.config import PipelineConfig
from inventra.data.schemas import FLAG_COLUMNS

_REQUIRED = ("id", "date", "sales", "sell_price")


def probable_stockout_mask(
    sales: NDArray[np.integer],
    min_run: int,
    window_days: int,
    threshold: float,
) -> NDArray[np.bool_]:
    """Flag the days of implausibly long post-launch zero runs in one series."""
    values = np.asarray(sales, dtype=np.float64)
    observed = ~np.isnan(values)
    positive = observed & (np.nan_to_num(values) > 0)
    flags = np.zeros(values.shape[0], dtype=bool)
    if not positive.any():
        return flags
    launch = int(positive.argmax())
    zero = observed & ~positive
    zero[:launch] = False
    edges = np.diff(np.concatenate(([0], zero.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    lengths = ends - starts
    long_runs = lengths >= min_run
    if not long_runs.any():
        return flags
    starts, ends, lengths = starts[long_runs], ends[long_runs], lengths[long_runs]
    cumulative = np.concatenate(([0], np.cumsum(positive)))
    observed_cum = np.concatenate(([0], np.cumsum(observed)))
    window_start = np.maximum(starts - window_days, launch)
    window_len = observed_cum[starts] - observed_cum[window_start]
    window_hits = cumulative[starts] - cumulative[window_start]
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(window_len > 0, window_hits / window_len, 0.0)
    implausible = (rate > 0) & (np.power(1.0 - rate, lengths) < threshold)
    for start, end in zip(starts[implausible], ends[implausible], strict=True):
        flags[start:end] = True
    return flags


def add_availability_flags(panel: pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
    """Return a copy of `panel` with the four boolean availability columns added.

    `panel` must be sorted by `id` then `date` with the same number of days for every series
    (as produced by `build_panel`).
    """
    missing = [name for name in _REQUIRED if name not in panel.columns]
    if missing:
        raise ValueError(f"panel is missing columns {missing}")
    out = panel.copy()
    if out.empty:
        for name in FLAG_COLUMNS:
            out[name] = pd.Series(dtype=bool)
        return out
    ids = out["id"].astype("str").to_numpy()
    if not (ids[1:] >= ids[:-1]).all():
        raise ValueError("panel must be sorted by id")
    counts = out.groupby("id", observed=True, sort=False).size().to_numpy()
    if (counts != counts[0]).any():
        raise ValueError("every series must have the same number of days")
    n_days = int(counts[0])
    sales = out["sales"].to_numpy().reshape(-1, n_days)
    dates = out["date"].to_numpy().reshape(-1, n_days)
    if (np.diff(dates, axis=1) <= np.timedelta64(0, "D")).any():
        raise ValueError("panel must be sorted by date within each series")

    prelaunch = np.cumsum(sales > 0, axis=1) == 0
    stockout = np.vstack(
        [
            probable_stockout_mask(
                row,
                config.stockout_min_run,
                config.rate_window_days,
                config.stockout_prob_threshold,
            )
            for row in sales
        ]
    )
    out["is_prelaunch"] = prelaunch.reshape(-1)
    out["is_unpriced"] = out["sell_price"].isna().to_numpy()
    out["is_probable_stockout"] = stockout.reshape(-1)
    missing_day = np.isnan(out["sales"].to_numpy(dtype=np.float64))
    out["is_unavailable"] = (
        out["is_prelaunch"] | out["is_unpriced"] | out["is_probable_stockout"] | missing_day
    ).astype(bool)
    return out
