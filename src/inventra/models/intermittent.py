"""Croston, SBA and TSB forecasters for intermittent demand, with negative-binomial intervals.

All three keep two exponentially smoothed states per series and forecast a flat demand rate:

- **Croston** (Croston, 1972): smooths the non-zero demand size z and the interval p between
  demands, both updated only on days with a sale. Forecast = z / p.
- **SBA** (Syntetos and Boylan, 2005): Croston multiplied by (1 - alpha / 2), which removes
  Croston's upward bias.
- **TSB** (Teunter, Syntetos and Babai, 2011): smooths the probability d that a sale occurs on
  every observed day (with beta), and the size z on sale days (with alpha). Forecast = d * z, so
  the forecast decays during long gaps.

Masked training days (missing `target`) are skipped: they neither count as zero demand nor
advance the interval counter, because their true demand is unknown. States start at the first
observed sale. Before it the forecast is 0.

**Intervals.** Each series gets a negative-binomial predictive distribution with mean equal to
the point forecast and dispersion k from the method-of-moments fit to its own observed
post-launch training days, over the last 364 days: k = m² / (v - m) when the variance v exceeds
the mean m, otherwise Poisson. Quantiles are the smallest counts whose CDF reaches p. Parameter
uncertainty is ignored, so intervals may be too narrow (Prak and Teunter, 2019).

**Tuning.** `tune` picks alpha (and beta for TSB) per demand segment from a small grid. It uses
only the tuning folds, scored by mean per-series MASE, and each series takes its segment at each
fold's own cutoff. Segments without a tuned value use the best setting across all series.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from inventra.config import PipelineConfig
from inventra.evaluation.backtest import FoldContext, quantile_column, run_backtest
from inventra.evaluation.splits import Fold

Method = Literal["croston", "sba", "tsb"]
METHODS: tuple[Method, ...] = ("croston", "sba", "tsb")
METHOD_BY_NAME: dict[str, Method] = {"croston": "croston", "sba": "sba", "tsb": "tsb"}
ALPHA_GRID: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3)
BETA_GRID: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3)
DISPERSION_WINDOW = 364
ALL_SEGMENTS = "__all__"


@dataclass(frozen=True)
class Params:
    """Smoothing constants: alpha for sizes and intervals, beta for TSB's demand probability."""

    alpha: float
    beta: float = 0.1

    def __post_init__(self) -> None:
        if not (0 < self.alpha <= 1 and 0 < self.beta <= 1):
            raise ValueError("alpha and beta must be in (0, 1]")


DEFAULT_PARAMS = Params(alpha=0.1, beta=0.1)


def smoothed_rate(
    values: NDArray[np.float64],
    method: Method,
    alpha: NDArray[np.float64],
    beta: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Final forecast rate per row of a (series, day) array, with NaN meaning a masked day.

    `alpha` and `beta` are per-row arrays, so many series and parameter settings run together.
    """
    n_rows = values.shape[0]
    size = np.zeros(n_rows)
    interval = np.ones(n_rows)
    prob = np.zeros(n_rows)
    since = np.zeros(n_rows)
    started = np.zeros(n_rows, dtype=bool)
    for column in values.T:
        observed = ~np.isnan(column)
        demand = observed & (np.nan_to_num(column) > 0)
        since += observed
        first = demand & ~started
        update = demand & started
        if method == "tsb":
            prob = np.where(started & observed, prob + beta * (demand - prob), prob)
            size = np.where(update, size + alpha * (column - size), size)
            prob = np.where(first, 1.0 / np.maximum(since, 1.0), prob)
            size = np.where(first, column, size)
        else:
            size = np.where(update, size + alpha * (column - size), size)
            interval = np.where(update, interval + alpha * (since - interval), interval)
            size = np.where(first, column, size)
            interval = np.where(first, since, interval)
        since = np.where(demand, 0.0, since)
        started |= first
    if method == "tsb":
        rate = prob * size
    else:
        rate = size / interval
        if method == "sba":
            rate = rate * (1 - alpha / 2)
    return np.where(started, rate, 0.0)


def nb_dispersion(
    values: NDArray[np.float64], window: int = DISPERSION_WINDOW
) -> NDArray[np.float64]:
    """Method-of-moments negative-binomial k per series from observed post-launch days.

    Returns `inf` (Poisson) when the data are not over-dispersed or too short to tell.
    """
    k = np.full(values.shape[0], np.inf)
    for row, series in enumerate(values):
        observed = series[~np.isnan(series)]
        launched = np.flatnonzero(observed > 0)
        if launched.size == 0:
            continue
        recent = observed[launched[0] :][-window:]
        if recent.size < 2:
            continue
        mean, var = float(recent.mean()), float(recent.var(ddof=1))
        if mean > 0 and var > mean:
            k[row] = mean**2 / (var - mean)
    return k


def nb_quantiles(
    mean: NDArray[np.float64], k: NDArray[np.float64], quantiles: Sequence[float]
) -> NDArray[np.float64]:
    """Quantiles of NB(mean, k) per row (Poisson where k is inf): smallest x with CDF >= p."""
    probs = np.asarray(quantiles, dtype=np.float64)
    out = np.zeros((mean.size, probs.size))
    if probs.size == 0:
        return out
    mean = np.maximum(mean, 0.0)
    poisson = ~np.isfinite(k)
    k_safe = np.where(poisson, 1.0, k)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.where(poisson, np.log(mean), np.log(mean / (k_safe + mean)))
        log_pmf = np.where(poisson, -mean, k_safe * np.log(k_safe / (k_safe + mean)))
    variance = mean + np.where(poisson, 0.0, mean**2 / k_safe)
    cap = int(np.ceil(np.max(mean + 20 * np.sqrt(variance) + 20))) if mean.size else 0
    cdf = np.exp(log_pmf)
    found = np.zeros((mean.size, probs.size), dtype=bool)
    reached = cdf[:, None] >= probs[None, :]
    found |= reached
    for x in range(1, cap + 1):
        if found.all():
            break
        step = np.where(poisson, -np.log(x), np.log((x - 1 + k_safe) / x))
        log_pmf = log_pmf + step + log_ratio
        cdf = cdf + np.exp(log_pmf)
        reached = (cdf[:, None] >= probs[None, :]) & ~found
        out[reached] = x
        found |= reached
    out[~found] = cap
    out[mean[:, None].repeat(probs.size, axis=1) == 0] = 0.0
    return out


def _target_matrix(history: pd.DataFrame) -> tuple[NDArray[np.str_], NDArray[np.float64]]:
    ordered = history.sort_values(["id", "d_num"], kind="stable")
    ids = pd.unique(ordered["id"].astype("str").to_numpy()).astype(str)
    values = ordered["target"].to_numpy(dtype=np.float64).reshape(len(ids), -1)
    return ids, values


@dataclass(frozen=True)
class IntermittentForecaster:
    """Croston, SBA or TSB with per-segment parameters and negative-binomial intervals."""

    name: str
    method: Method
    params: Mapping[str, Params] = field(default_factory=dict)
    default: Params = DEFAULT_PARAMS

    def _params_for(
        self, segments: Sequence[str]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        fallback = self.params.get(ALL_SEGMENTS, self.default)
        chosen = [self.params.get(segment, fallback) for segment in segments]
        alpha = np.array([p.alpha for p in chosen], dtype=np.float64)
        beta = np.array([p.beta for p in chosen], dtype=np.float64)
        return alpha, beta

    def forecast(
        self,
        history: pd.DataFrame,
        future: pd.DataFrame,
        quantiles: Sequence[float],
        context: FoldContext,
    ) -> pd.DataFrame:
        """Flat rate forecast per series, with negative-binomial quantiles."""
        ids, values = _target_matrix(history)
        segments = [str(context.segments.get(series, ALL_SEGMENTS)) for series in ids]
        alpha, beta = self._params_for(segments)
        rate = smoothed_rate(values, self.method, alpha, beta)
        q = nb_quantiles(rate, nb_dispersion(values), quantiles)
        days = np.sort(future["d_num"].unique())
        out = pd.DataFrame(
            {
                "id": np.repeat(ids, len(days)),
                "d_num": np.tile(days, len(ids)).astype(np.int16),
                "point": np.repeat(rate, len(days)),
            }
        )
        for index, p in enumerate(quantiles):
            out[quantile_column(p)] = np.repeat(q[:, index], len(days))
        return out


def make_forecaster(
    method: Method, params: Mapping[str, Params] | None = None
) -> IntermittentForecaster:
    """Build a named Croston, SBA or TSB forecaster."""
    return IntermittentForecaster(name=method, method=method, params=dict(params or {}))


@dataclass(frozen=True)
class TuningResult:
    """Chosen parameters per segment and the full grid of tuning scores."""

    method: Method
    params: dict[str, Params]
    grid: pd.DataFrame


def _grid(method: Method) -> list[Params]:
    betas = BETA_GRID if method == "tsb" else (DEFAULT_PARAMS.beta,)
    return [Params(alpha, beta) for alpha in ALPHA_GRID for beta in betas]


def series_mase(predictions: pd.DataFrame) -> pd.DataFrame:
    """Per (model, fold, series) MASE on scored days, with the series' fold segment."""
    rows = predictions.assign(
        abs_err=(predictions["actual"] - predictions["point"]).abs() * predictions["scored"]
    )
    per = rows.groupby(["model", "fold", "id"], observed=True).agg(
        abs_err=("abs_err", "sum"),
        n_scored=("scored", "sum"),
        scale=("scale", "first"),
        segment=("segment", "first"),
    )
    defined = (per["n_scored"] > 0) & per["scale"].notna()
    per["mase"] = np.where(
        defined, per["abs_err"] / per["n_scored"].clip(lower=1) / per["scale"], np.nan
    )
    return per.reset_index()


def tune(
    panel: pd.DataFrame, config: PipelineConfig, method: Method, folds: Sequence[Fold]
) -> TuningResult:
    """Choose parameters per segment by mean per-series MASE over the given tuning folds."""
    if any(fold.kind != "tune" for fold in folds):
        raise ValueError("tuning may only use tuning folds")
    candidates = _grid(method)
    forecasters = [
        IntermittentForecaster(
            name=f"{method}|{p.alpha}|{p.beta}", method=method, params={}, default=p
        )
        for p in candidates
    ]
    result = run_backtest(panel, forecasters, config, folds=folds, quantiles=())
    per = series_mase(result.predictions)
    per[["alpha", "beta"]] = per["model"].str.split("|", expand=True)[[1, 2]].astype(float)
    by_segment = (
        per.groupby(["segment", "alpha", "beta"], observed=True)["mase"]
        .agg(mase_mean="mean", n="count")
        .reset_index()
    )
    overall = per.groupby(["alpha", "beta"])["mase"].agg(mase_mean="mean", n="count").reset_index()
    overall.insert(0, "segment", ALL_SEGMENTS)
    grid = pd.concat([by_segment, overall], ignore_index=True)
    params: dict[str, Params] = {}
    for segment, rows in grid.groupby("segment", observed=True):
        rows = rows.dropna(subset=["mase_mean"]).sort_values(["mase_mean", "alpha", "beta"])
        if not rows.empty:
            best = rows.iloc[0]
            params[str(segment)] = Params(float(best["alpha"]), float(best["beta"]))
    return TuningResult(method, params, grid)
