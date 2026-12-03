"""Kalman-filter forecasters: local level, local level + weekly seasonal, local linear trend.

All three are linear Gaussian state-space models (Harvey, 1990; Durbin and Koopman, 2012):

    y_t     = Z a_t + e_t,        e_t ~ N(0, s2)
    a_{t+1} = T a_t + n_t,        n_t ~ N(0, s2 * Q)

- **LL** (local level): state = level. Q = [q].
- **LL+S7**: state = (level, 6 dummy-seasonal states). The weekday effects sum to zero over a
  week, plus noise. Q = diag(q_level, q_seasonal, 0, ...).
- **LLT** (local linear trend): state = (level, slope). Q = diag(q_level, q_slope).

The variance ratios in Q are relative to the observation variance s2. For each candidate ratio,
s2 is "concentrated out" (estimated in closed form), and the per-series ratios with the highest
concentrated log-likelihood are chosen from a log-spaced grid. Fitting uses each fold's training
window only. The first `burn_in` observed days of each series are left out of the likelihood
because the initial state is approximately diffuse (variance `KAPPA`).

**Masked days** (missing `target`) skip the update step, so they are treated as missing, not as
zero demand. With `missing="zero"` they are fed as zeros instead (for the Step 4 comparison
only).

**Forecasts** are the h-step means, clipped at 0. Intervals are either Gaussian (mean ± z·sd,
clipped at 0) or "empirical": the standardised one-step residuals over the last 364 training
days give the quantiles, which are scaled by each horizon's predicted standard deviation.
Neither interval type includes parameter uncertainty.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from inventra.evaluation.backtest import FoldContext, quantile_column

Variant = Literal["ll", "ll_s7", "llt"]
Intervals = Literal["gaussian", "empirical"]
Missing = Literal["skip", "zero"]
VARIANTS: tuple[Variant, ...] = ("ll", "ll_s7", "llt")
VARIANT_BY_NAME: dict[str, Variant] = {"ll": "ll", "ll_s7": "ll_s7", "llt": "llt"}
KAPPA = 1e6
BURN_IN = 7
RESIDUAL_WINDOW = 364
SEASON = 7

_LEVEL_GRID = tuple(10.0**e for e in np.arange(-4.0, 2.01, 0.5))
GRIDS: dict[Variant, tuple[tuple[float, ...], ...]] = {
    "ll": tuple((q,) for q in _LEVEL_GRID),
    "ll_s7": tuple((q, s) for q in (1e-4, 1e-3, 1e-2, 1e-1, 1.0) for s in (1e-6, 1e-4, 1e-2, 1e-1)),
    "llt": tuple((q, s) for q in (1e-4, 1e-3, 1e-2, 1e-1, 1.0) for s in (1e-8, 1e-6, 1e-4)),
}


@dataclass(frozen=True)
class System:
    """Observation vector Z, transition T and which state each variance ratio drives."""

    Z: NDArray[np.float64]
    T: NDArray[np.float64]
    noise_states: tuple[int, ...]

    @property
    def m(self) -> int:
        """Number of states."""
        return int(self.Z.size)


def system(variant: Variant) -> System:
    """State-space matrices for a variant."""
    if variant == "ll":
        return System(np.array([1.0]), np.array([[1.0]]), (0,))
    if variant == "llt":
        return System(np.array([1.0, 0.0]), np.array([[1.0, 1.0], [0.0, 1.0]]), (0, 1))
    m = 1 + SEASON - 1
    z = np.zeros(m)
    z[0] = z[1] = 1.0
    t = np.zeros((m, m))
    t[0, 0] = 1.0
    t[1, 1:] = -1.0
    for row in range(2, m):
        t[row, row - 1] = 1.0
    return System(z, t, (0, 1))


def _q_matrix(sys: System, ratios: NDArray[np.float64]) -> NDArray[np.float64]:
    q = np.zeros((ratios.shape[0], sys.m, sys.m))
    for column, state in enumerate(sys.noise_states):
        q[:, state, state] = ratios[:, column]
    return q


@dataclass
class FilterResult:
    """Output of `kalman_filter` for each row."""

    loglik: NDArray[np.float64]
    sigma2: NDArray[np.float64]
    n_used: NDArray[np.int64]
    state: NDArray[np.float64]
    cov: NDArray[np.float64]
    predictions: NDArray[np.float64] | None = None
    std_residuals: NDArray[np.float64] | None = None
    level: NDArray[np.float64] | None = None


def kalman_filter(
    values: NDArray[np.float64],
    variant: Variant,
    ratios: NDArray[np.float64],
    burn_in: int = BURN_IN,
    record: bool = False,
) -> FilterResult:
    """Run the filter on a (rows, days) array with NaN as missing; `ratios` is (rows, k).

    Returns the concentrated log-likelihood, the estimated s2, and the predicted state and
    covariance for the day after the last one (in units where s2 = 1). With `record`, it also
    returns one-step predictions, standardised residuals and the filtered level for every day.
    """
    sys = system(variant)
    rows, n_days = values.shape
    q = _q_matrix(sys, ratios)
    a = np.zeros((rows, sys.m))
    p = np.repeat((KAPPA * np.eye(sys.m))[None], rows, axis=0)
    sum_v2f = np.zeros(rows)
    sum_logf = np.zeros(rows)
    n_used = np.zeros(rows, dtype=np.int64)
    seen = np.zeros(rows, dtype=np.int64)
    preds = np.full((rows, n_days), np.nan) if record else None
    resid = np.full((rows, n_days), np.nan) if record else None
    level = np.full((rows, n_days), np.nan) if record else None
    z, t = sys.Z, sys.T
    for day in range(n_days):
        y = values[:, day]
        observed = ~np.isnan(y)
        pz = p @ z
        f = pz @ z + 1.0
        mean = a @ z
        v = np.where(observed, y - mean, 0.0)
        if preds is not None:
            preds[:, day] = mean
        seen += observed
        use = observed & (seen > burn_in)
        sum_v2f += np.where(use, v * v / f, 0.0)
        sum_logf += np.where(use, np.log(f), 0.0)
        n_used += use
        gain = pz / f[:, None]
        a_f = np.where(observed[:, None], a + gain * v[:, None], a)
        p_f = np.where(
            observed[:, None, None], p - np.einsum("si,sj->sij", pz, pz) / f[:, None, None], p
        )
        if resid is not None and level is not None:
            resid[:, day] = np.where(observed, v / np.sqrt(f), np.nan)
            level[:, day] = a_f[:, 0]
        a = a_f @ t.T
        p = np.einsum("ij,sjk,lk->sil", t, p_f, t) + q
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma2 = np.where(n_used > 0, sum_v2f / np.maximum(n_used, 1), np.nan)
        loglik = np.where(
            n_used > 0,
            -0.5 * n_used * (np.log(2 * np.pi) + 1 + np.log(np.maximum(sigma2, 1e-12)))
            - 0.5 * sum_logf,
            -np.inf,
        )
    if resid is not None:
        resid = resid / np.sqrt(np.maximum(sigma2, 1e-12))[:, None]
    return FilterResult(loglik, sigma2, n_used, a, p, preds, resid, level)


@dataclass
class Fit:
    """Per-series fitted model at a cutoff."""

    ids: NDArray[np.str_]
    variant: Variant
    ratios: NDArray[np.float64]
    loglik: NDArray[np.float64]
    sigma2: NDArray[np.float64]
    n_used: NDArray[np.int64]
    state: NDArray[np.float64]
    cov: NDArray[np.float64]
    std_residuals: NDArray[np.float64]
    level: NDArray[np.float64]

    @property
    def n_params(self) -> int:
        """Estimated parameters per series: s2 plus the variance ratios."""
        return 1 + len(GRIDS[self.variant][0])

    @property
    def aic(self) -> NDArray[np.float64]:
        """Akaike information criterion from the concentrated log-likelihood."""
        return np.asarray(-2 * self.loglik + 2 * self.n_params, dtype=np.float64)


def fit(
    ids: NDArray[np.str_],
    values: NDArray[np.float64],
    variant: Variant,
    fixed: Sequence[float] | None = None,
) -> Fit:
    """Choose each series' variance ratios by concentrated maximum likelihood over the grid.

    With `fixed`, every series uses those ratios (for the noise study). Series with too few
    observations to fit use the ratios with the best total log-likelihood across series.
    """
    if fixed is not None:
        chosen = np.repeat(np.asarray(fixed, dtype=np.float64)[None], len(ids), axis=0)
    else:
        grid = np.asarray(GRIDS[variant], dtype=np.float64)
        stacked = np.repeat(values, len(grid), axis=0)
        ratios = np.tile(grid, (len(ids), 1))
        trial = kalman_filter(stacked, variant, ratios)
        loglik = trial.loglik.reshape(len(ids), len(grid))
        finite = np.isfinite(loglik)
        totals = np.where(finite, loglik, 0.0).sum(axis=0)
        best_overall = int(np.argmax(totals))
        best = np.where(
            finite.any(axis=1), np.argmax(np.where(finite, loglik, -np.inf), axis=1), best_overall
        )
        chosen = grid[best]
    final = kalman_filter(values, variant, chosen, record=True)
    assert final.std_residuals is not None and final.level is not None
    return Fit(
        ids,
        variant,
        chosen,
        final.loglik,
        final.sigma2,
        final.n_used,
        final.state,
        final.cov,
        final.std_residuals,
        final.level,
    )


def forecast_moments(model: Fit, horizon: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """h-step predictive means and variances, each (series, horizon), before clipping."""
    sys = system(model.variant)
    q = _q_matrix(sys, model.ratios)
    a, p = model.state.copy(), model.cov.copy()
    means = np.zeros((len(model.ids), horizon))
    variances = np.zeros((len(model.ids), horizon))
    s2 = np.nan_to_num(model.sigma2, nan=0.0)
    for h in range(horizon):
        means[:, h] = a @ sys.Z
        variances[:, h] = s2 * ((p @ sys.Z) @ sys.Z + 1.0)
        a = a @ sys.T.T
        p = np.einsum("ij,sjk,lk->sil", sys.T, p, sys.T) + q
    return means, variances


def _residual_quantiles(model: Fit, quantiles: Sequence[float]) -> NDArray[np.float64]:
    out = np.zeros((len(model.ids), len(quantiles)))
    if not quantiles:
        return out
    recent = model.std_residuals[:, -RESIDUAL_WINDOW:]
    usable = (~np.isnan(recent)).sum(axis=1) >= 10
    normal = np.array([NormalDist().inv_cdf(p) for p in quantiles])
    out[:] = normal
    if usable.any():
        out[usable] = np.nanquantile(recent[usable], list(quantiles), axis=1).T
    return out


def predictive_quantiles(
    model: Fit, horizon: int, quantiles: Sequence[float], intervals: Intervals
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return (point, quantiles (series, horizon, p), raw lower 5% bound) for a fitted model."""
    means, variances = forecast_moments(model, horizon)
    sd = np.sqrt(np.maximum(variances, 0.0))
    if intervals == "gaussian":
        z = np.array([NormalDist().inv_cdf(p) for p in quantiles])
        scores = np.broadcast_to(z, (len(model.ids), len(quantiles)))
    else:
        scores = _residual_quantiles(model, quantiles)
    raw = means[:, :, None] + sd[:, :, None] * scores[:, None, :]
    raw = np.sort(raw, axis=2)
    lower_raw = means + sd * NormalDist().inv_cdf(0.05)
    return np.clip(means, 0.0, None), np.clip(raw, 0.0, None), lower_raw


def _target_matrix(history: pd.DataFrame) -> tuple[NDArray[np.str_], NDArray[np.float64]]:
    ordered = history.sort_values(["id", "d_num"], kind="stable")
    ids = pd.unique(ordered["id"].astype("str").to_numpy()).astype(str)
    values = ordered["target"].to_numpy(dtype=np.float64).reshape(len(ids), -1)
    return ids, values


@dataclass
class KalmanForecaster:
    """A Kalman-filter forecaster for the backtest harness.

    Fits are cached per fold, so forecasters that share a `cache` (for example the Gaussian and
    empirical versions of one variant) fit only once.
    """

    name: str
    variant: Variant
    intervals: Intervals = "empirical"
    missing: Missing = "skip"
    fixed: tuple[float, ...] | None = None
    cache: dict[tuple[str, str, str, tuple[float, ...] | None], Fit] = field(default_factory=dict)
    last_fit: Fit | None = None
    lower_below_zero: dict[str, float] = field(default_factory=dict)

    def fit_for(self, history: pd.DataFrame, fold_name: str) -> Fit:
        """Fit (or reuse) the model for one fold's history."""
        key = (fold_name, self.variant, self.missing, self.fixed)
        if key not in self.cache:
            ids, values = _target_matrix(history)
            if self.missing == "zero":
                values = np.nan_to_num(values, nan=0.0)
            self.cache[key] = fit(ids, values, self.variant, self.fixed)
        return self.cache[key]

    def forecast(
        self,
        history: pd.DataFrame,
        future: pd.DataFrame,
        quantiles: Sequence[float],
        context: FoldContext,
    ) -> pd.DataFrame:
        """Clipped h-step means, with Gaussian or empirical quantiles."""
        model = self.fit_for(history, context.fold.name)
        self.last_fit = model
        days = np.sort(future["d_num"].unique())
        point, q, lower_raw = predictive_quantiles(model, len(days), quantiles, self.intervals)
        self.lower_below_zero[context.fold.name] = float((lower_raw < 0).mean())
        out = pd.DataFrame(
            {
                "id": np.repeat(model.ids, len(days)),
                "d_num": np.tile(days, len(model.ids)).astype(np.int16),
                "point": point.reshape(-1),
            }
        )
        for index, p in enumerate(quantiles):
            out[quantile_column(p)] = q[:, :, index].reshape(-1)
        return out


def make_kalman(
    variant: Variant,
    intervals: Intervals = "empirical",
    *,
    missing: Missing = "skip",
    fixed: tuple[float, ...] | None = None,
    cache: dict[tuple[str, str, str, tuple[float, ...] | None], Fit] | None = None,
    name: str | None = None,
) -> KalmanForecaster:
    """Build a named Kalman forecaster."""
    label = name or f"kalman_{variant}" + ("" if intervals == "empirical" else "_gauss")
    return KalmanForecaster(
        name=label,
        variant=variant,
        intervals=intervals,
        missing=missing,
        fixed=fixed,
        cache=cache if cache is not None else {},
    )


def steady_state_gain(q: float) -> float:
    """Closed-form steady-state gain of the local level model for signal-to-noise ratio q.

    The predicted variance P solves P = P / (P + 1) + q, i.e. P^2 - qP - q = 0, and the gain
    is P / (P + 1). This is the weight the filter gives each new observation, the same role as
    the smoothing constant of simple exponential smoothing.
    """
    p_pred = (q + np.sqrt(q * q + 4 * q)) / 2
    return float(p_pred / (p_pred + 1))


def days_to_adjust(q: float, share: float = 0.9) -> int:
    """Days for the steady-state level to absorb `share` of a permanent step change."""
    gain = steady_state_gain(q)
    return int(np.ceil(np.log(1 - share) / np.log(1 - gain))) if 0 < gain < 1 else 1
