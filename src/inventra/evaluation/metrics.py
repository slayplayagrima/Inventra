"""Forecast accuracy metrics with masking.

Every function takes a boolean `scored` array: only positions where it is True count. Masked
days (pre-launch, unpriced or probable stockout) are excluded rather than scored as zero
demand. A metric that cannot be computed (for example WAPE when actual demand is zero) returns
NaN; callers report such cases separately instead of dropping them silently.

Definitions follow Hyndman & Athanasopoulos, Forecasting: Principles and Practice (3rd ed.),
chapter 5:

- WAPE = sum|y - f| / sum y
- bias = (sum f - sum y) / sum y
- MASE = mean|y - f| / scale, where scale is the in-sample seasonal-naive MAE (lag m) on the
  series' own training data
- pinball loss Q_p = 2(1 - p)(f - y) if y < f, else 2p(y - f), so Q_0.5 is the absolute error
- interval coverage = share of actuals inside [lower, upper]
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

SEASON = 7


def _prepare(
    actual: ArrayLike, forecast: ArrayLike, scored: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    y = np.asarray(actual, dtype=np.float64)
    f = np.asarray(forecast, dtype=np.float64)
    keep = np.asarray(scored, dtype=bool)
    if not (y.shape == f.shape == keep.shape):
        raise ValueError("actual, forecast and scored must have the same shape")
    return y[keep], f[keep]


def wape(actual: ArrayLike, forecast: ArrayLike, scored: ArrayLike) -> float:
    """Weighted absolute percentage error; NaN when scored actuals sum to zero."""
    y, f = _prepare(actual, forecast, scored)
    total = y.sum()
    return float(np.abs(y - f).sum() / total) if total > 0 else float("nan")


def bias(actual: ArrayLike, forecast: ArrayLike, scored: ArrayLike) -> float:
    """Relative bias, positive when over-forecasting; NaN when scored actuals sum to zero."""
    y, f = _prepare(actual, forecast, scored)
    total = y.sum()
    return float((f.sum() - total) / total) if total > 0 else float("nan")


def mae(actual: ArrayLike, forecast: ArrayLike, scored: ArrayLike) -> float:
    """Mean absolute error over scored positions; NaN when nothing is scored."""
    y, f = _prepare(actual, forecast, scored)
    return float(np.abs(y - f).mean()) if y.size else float("nan")


def seasonal_naive_scale(history: ArrayLike, season: int = SEASON) -> float:
    """In-sample MAE of the lag-`season` naive forecast, skipping pairs with a missing value.

    `history` is the training target with masked days as NaN. Returns NaN when there are no
    valid pairs or the scale is zero (MASE is then undefined).
    """
    values = np.asarray(history, dtype=np.float64)
    if values.size <= season:
        return float("nan")
    diffs = np.abs(values[season:] - values[:-season])
    diffs = diffs[~np.isnan(diffs)]
    if diffs.size == 0:
        return float("nan")
    scale = float(diffs.mean())
    return scale if scale > 0 else float("nan")


def mase(actual: ArrayLike, forecast: ArrayLike, scored: ArrayLike, scale: float) -> float:
    """Mean absolute scaled error for one series; NaN if the scale or scored days are missing."""
    error = mae(actual, forecast, scored)
    if np.isnan(scale) or scale <= 0 or np.isnan(error):
        return float("nan")
    return error / scale


def pinball(actual: ArrayLike, quantile_forecast: ArrayLike, p: float, scored: ArrayLike) -> float:
    """Mean pinball (quantile) loss at level `p`, with the factor 2 so Q_0.5 equals MAE."""
    if not 0 < p < 1:
        raise ValueError("p must be strictly between 0 and 1")
    y, f = _prepare(actual, quantile_forecast, scored)
    if not y.size:
        return float("nan")
    loss = np.where(y < f, 2 * (1 - p) * (f - y), 2 * p * (y - f))
    return float(loss.mean())


def coverage(actual: ArrayLike, lower: ArrayLike, upper: ArrayLike, scored: ArrayLike) -> float:
    """Share of scored actuals inside [lower, upper]; NaN when nothing is scored."""
    y, lo = _prepare(actual, lower, scored)
    _, hi = _prepare(actual, upper, scored)
    if not y.size:
        return float("nan")
    return float(((y >= lo) & (y <= hi)).mean())


def mean_width(lower: ArrayLike, upper: ArrayLike, scored: ArrayLike) -> float:
    """Mean interval width over scored positions."""
    lo, hi = _prepare(lower, upper, scored)
    return float((hi - lo).mean()) if lo.size else float("nan")
