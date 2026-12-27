"""Demand over the protection window W = L + R, and its uncertainty.

Replenishment needs the total demand from now until the next order arrives, not single-day
demand. For a forecast made at fold origin c and a review r days later, the window covers days
c + r + 1 .. c + r + W:

- **Point:** F = the sum of the model's daily point forecasts over the window. A 28-day
  forecast is extended past day 28 by repeating its last week. That is exact for the models
  used here: SBA is flat, and Kalman LL+S7 has no trend and a 7-day seasonal pattern.
- **Empirical safety stock (primary):** on the tuning folds only, standardised window errors
  e = (A - F) / sqrt(F + 1) are pooled per (model, segment, W). Here A is recorded demand over
  the window, and the segment is the series' segment at that fold's cutoff. Safety stock for
  service level a is SS = q_a(e) * sqrt(F + 1). Calibration windows must end on or before the
  first test cutoff, so no test-period sale is ever used.
- **Kalman cumulative Gaussian (comparison):** Var(sum of y over the window), from the state
  covariance across days (not by summing daily variances), plus the observation noise.
- **Sum of daily quantiles (contrast only, never used):** adding daily q_a values is not the
  q_a of the sum. It is shown only to demonstrate the error.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from inventra.evaluation.backtest import quantile_column
from inventra.models.kalman import Fit, _q_matrix, system

HORIZON = 28
ALL_SEGMENTS = "all"


def extend_paths(paths: NDArray[np.float64], total: int) -> NDArray[np.float64]:
    """Extend (series, 28) daily paths to `total` days by repeating the last 7 days."""
    if total <= paths.shape[1]:
        return paths[:, :total]
    out = np.zeros((paths.shape[0], total))
    out[:, : paths.shape[1]] = paths
    for h in range(paths.shape[1], total):
        out[:, h] = out[:, h - 7]
    return out


@dataclass(frozen=True)
class FoldPaths:
    """One model's forecasts from one fold origin."""

    fold: str
    kind: str
    origin: int
    ids: NDArray[np.str_]
    point: NDArray[np.float64]
    quantiles: Mapping[float, NDArray[np.float64]]
    segments: NDArray[np.str_]


def fold_paths(
    predictions: pd.DataFrame,
    model: str,
    fold_kinds: Mapping[str, tuple[str, int]],
    quantiles: Sequence[float] = (),
) -> list[FoldPaths]:
    """Collect each fold's (series, 28) point and quantile paths for `model`."""
    out = []
    rows = predictions[predictions["model"] == model]
    for fold, group in rows.groupby("fold", sort=True):
        group = group.sort_values(["id", "d_num"], kind="stable")
        ids = pd.unique(group["id"].to_numpy()).astype(str)
        n = len(ids)
        kind, origin = fold_kinds[str(fold)]
        out.append(
            FoldPaths(
                str(fold),
                kind,
                origin,
                ids,
                group["point"].to_numpy(dtype=np.float64).reshape(n, -1),
                {
                    p: group[quantile_column(p)].to_numpy(dtype=np.float64).reshape(n, -1)
                    for p in quantiles
                },
                group.groupby("id", sort=True)["segment"]
                .first()
                .reindex(ids)
                .astype(str)
                .to_numpy(dtype=str),
            )
        )
    return out


def window_table(
    paths: Sequence[FoldPaths],
    sales: pd.DataFrame,
    stockout: pd.DataFrame,
    offsets: Sequence[int],
    window: int,
    last_actual_day: int,
    model: str,
) -> pd.DataFrame:
    """One row per (fold, series, review offset): forecast F and recorded demand A over W days.

    `sales` and `stockout` are (series x day) frames indexed by id with integer day columns.
    Windows ending after `last_actual_day` are left out.
    """
    rows = []
    for fp in paths:
        horizon = max(offsets) + window
        point = extend_paths(fp.point, horizon)
        sales_block = sales.loc[list(fp.ids)]
        stock_block = stockout.loc[list(fp.ids)]
        for offset in offsets:
            start, end = fp.origin + offset + 1, fp.origin + offset + window
            if end > last_actual_day:
                continue
            days = list(range(start, end + 1))
            rows.append(
                pd.DataFrame(
                    {
                        "model": model,
                        "fold": fp.fold,
                        "kind": fp.kind,
                        "id": fp.ids,
                        "segment": fp.segments,
                        "offset": offset,
                        "window": window,
                        "start_day": start,
                        "end_day": end,
                        "forecast": point[:, offset : offset + window].sum(axis=1),
                        "actual": sales_block[days].to_numpy(dtype=np.float64).sum(axis=1),
                        "has_stockout": stock_block[days].to_numpy(dtype=bool).any(axis=1),
                    }
                )
            )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def standardised_error(
    actual: NDArray[np.float64], forecast: NDArray[np.float64]
) -> NDArray[np.float64]:
    """e = (A - F) / sqrt(F + 1)."""
    return (actual - forecast) / np.sqrt(np.maximum(forecast, 0.0) + 1.0)


def calibrate(
    windows: pd.DataFrame, alphas: Sequence[float], first_test_cutoff: int
) -> pd.DataFrame:
    """Empirical error quantiles per (model, segment, window, alpha) from tuning windows only.

    Raises if any window comes from a test fold or ends after the first test cutoff. An
    "all" segment row pools every segment and serves as the fallback.
    """
    if (windows["kind"] != "tune").any():
        raise ValueError("calibration may only use tuning-fold windows")
    if (windows["end_day"] > first_test_cutoff).any():
        raise ValueError("a calibration window ends after the first test cutoff")
    frame = windows.assign(
        e=standardised_error(windows["actual"].to_numpy(), windows["forecast"].to_numpy())
    )
    rows = []
    for key, group in frame.groupby(["model", "window"]):
        model, window = (str(part) for part in key)
        parts = [(ALL_SEGMENTS, group), *group.groupby("segment")]
        for segment, part in parts:
            for alpha in alphas:
                rows.append(
                    {
                        "model": model,
                        "window": int(window),
                        "segment": str(segment),
                        "alpha": alpha,
                        "q": float(np.quantile(part["e"], alpha)),
                        "n": len(part),
                    }
                )
    return pd.DataFrame(rows)


def lookup_quantile(
    calibration: pd.DataFrame,
    model: str,
    window: int,
    segments: Sequence[str] | NDArray[np.str_],
    alpha: float,
) -> NDArray[np.float64]:
    """The calibrated error quantile for each segment (falling back to the pooled value)."""
    table = calibration[
        (calibration["model"] == model)
        & (calibration["window"] == window)
        & np.isclose(calibration["alpha"], alpha)
    ].set_index("segment")["q"]
    fallback = float(table[ALL_SEGMENTS])
    return np.array([float(table.get(segment, fallback)) for segment in segments])


def interpolate_quantile(anchors: Mapping[int, float], window: int) -> float | None:
    """q for `window` days, linear in W between the two nearest calibrated anchor windows.

    An anchor window returns its own q. A window outside [min anchor, max anchor] returns None:
    nothing is extrapolated.
    """
    if window in anchors:
        return float(anchors[window])
    lower = [w for w in anchors if w < window]
    upper = [w for w in anchors if w > window]
    if not lower or not upper:
        return None
    a, b = max(lower), min(upper)
    t = (window - a) / (b - a)
    return float(anchors[a] + t * (anchors[b] - anchors[a]))


def empirical_safety_stock(
    forecast: NDArray[np.float64], q: NDArray[np.float64]
) -> NDArray[np.float64]:
    """SS = q_a(e) * sqrt(F + 1). It can be negative when forecasts run high."""
    return q * np.sqrt(np.maximum(forecast, 0.0) + 1.0)


def kalman_window_moments(
    model: Fit, offset: int, window: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Mean and variance of the sum of y over days origin+offset+1 .. origin+offset+window.

    Uses the full state covariance across days: Var(sum) = s2 * (sum over h, k of
    Z Cov(a_h, a_k) Z' + window).
    """
    sys = system(model.variant)
    q = _q_matrix(sys, model.ratios)
    a, p = model.state.copy(), model.cov.copy()
    z, t = sys.Z, sys.T
    n = len(model.ids)
    mean = np.zeros(n)
    total = np.zeros(n)
    for h in range(offset + window):
        if h >= offset:
            mean += a @ z
            u = p @ z
            total += u @ z
            for _ in range(h + 1, offset + window):
                u = u @ t.T
                total += 2 * (u @ z)
        a = a @ t.T
        p = np.einsum("ij,sjk,lk->sil", t, p, t) + q
    s2 = np.nan_to_num(model.sigma2, nan=0.0)
    return mean, s2 * (total + window)


def gaussian_window_quantile(
    mean: NDArray[np.float64], variance: NDArray[np.float64], alpha: float
) -> NDArray[np.float64]:
    """mean + z_a * sd, clipped at 0."""
    return np.maximum(mean + NormalDist().inv_cdf(alpha) * np.sqrt(np.maximum(variance, 0.0)), 0.0)


def sum_of_daily_quantiles(
    fp: FoldPaths, alpha: float, offset: int, window: int
) -> NDArray[np.float64]:
    """The wrong method, shown only for contrast: add up daily alpha-quantiles."""
    daily = extend_paths(fp.quantiles[alpha], offset + window)
    return daily[:, offset : offset + window].sum(axis=1)


def window_pinball(
    actual: NDArray[np.float64], quantile: NDArray[np.float64], alpha: float
) -> float:
    """Mean pinball loss of a window quantile (factor 2, as elsewhere)."""
    loss = np.where(
        actual < quantile, 2 * (1 - alpha) * (quantile - actual), 2 * alpha * (actual - quantile)
    )
    return float(loss.mean())
