"""The Step 6 inventory study, written to docs/results/inventory.md. All outcomes are SIMULATED.

Protocol (fixed before any test fold is scored):

1. **Forecasts.** Kalman LL+S7 (the default from `models.selection`) and SBA (tuned per segment
   on the tuning folds) are backtested on the 3 tuning folds and the 6 test folds.
2. **Calibration (tuning folds only).** Standardised errors of total demand over windows of
   W = L + R days are taken at review offsets 0, 7, 14 and 21 days after each tuning-fold origin,
   keeping only windows that end on or before the first test cutoff (day 1773). They are pooled
   per (model, segment, W), with segments as of each fold's cutoff.
3. **Lead-time validation (test folds).** Coverage P(A <= level) and window pinball loss for:
   - (a) empirical per-segment safety stock (primary);
   - (b) Kalman's cumulative Gaussian window distribution (comparison);
   - (c) the sum of daily quantiles (contrast only).
   The primary method is "validated" for (model, W, segment, a) when |coverage - a| <= 0.03 over
   all series and <= 0.05 within the segment. This is checked at a = 0.90 and 0.95.
4. **Simulation.** A contiguous 168-day replay (days 1774-1941, the six test windows back to
   back). Stock carries across folds, and every policy gets the same starting stock (14 days of
   the mean daily sales over days 1746-1773). Lost sales; reviews every R = 7 days; L in {2, 7}.
   A review on day d uses the latest fold origin at or before d (forecasts are not refreshed
   within a fold). Policies:
   - order-up-to (Kalman, SBA) at a in {0.80, 0.90, 0.95, 0.98};
   - a retailer rule S = b x (28-day mean daily sales at the same origin) x W, with b in
     {1.0, 1.25, 1.5, 2.0};
   - reorder point (Kalman, SBA) as a secondary comparison.
5. **Comparison at matched average inventory.** Each policy family traces a curve of fill rate
   against average stock. Curves are compared at the other policy's stock levels by linear
   interpolation (never extrapolated). Fill-rate differences use a paired bootstrap over series
   and the majority-of-folds rule. "Better" requires both.
6. **Censoring sensitivity.** Every simulated table is also computed without the series-fold
   blocks that contain a probable-stockout day.
"""

import argparse
import json
import resource
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from inventra.config import PipelineConfig
from inventra.evaluation.backtest import run_backtest
from inventra.evaluation.splits import make_folds
from inventra.inventory import leadtime as lt
from inventra.inventory.policy import recommend
from inventra.inventory.simulation import (
    simulate_order_up_to,
    simulate_reorder_point,
    summarise,
)
from inventra.models import intermittent
from inventra.models.kalman import KalmanForecaster
from inventra.models.selection import ModelSelection, build_forecaster

ALPHAS: tuple[float, ...] = (0.80, 0.90, 0.95, 0.98)
CHECK_ALPHAS: tuple[float, ...] = (0.90, 0.95)
LEADS: tuple[int, ...] = (2, 7)
REVIEW = 7
BUFFERS: tuple[float, ...] = (1.0, 1.25, 1.5, 2.0)
OFFSETS: tuple[int, ...] = (0, 7, 14, 21)
START_COVER_DAYS = 14
TOL_OVERALL = 0.03
TOL_SEGMENT = 0.05
MODELS: tuple[str, ...] = ("kalman_ll_s7", "sba")
SEGMENTS: tuple[str, ...] = ("smooth", "erratic", "intermittent", "lumpy")


def _peak_rss_mib() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(peak / 2**20 if sys.platform == "darwin" else peak / 2**10)


@dataclass
class InventoryStudy:
    """Everything the report needs."""

    calibration: pd.DataFrame
    validation: pd.DataFrame
    verdicts: pd.DataFrame
    simulated: pd.DataFrame
    sensitivity: pd.DataFrame
    comparisons: pd.DataFrame
    example: list[dict[str, Any]]
    timings: dict[str, float]
    peak_rss_mib: float
    info: dict[str, Any]


def _matrix(panel: pd.DataFrame, column: str) -> pd.DataFrame:
    table = panel.pivot_table(
        index=panel["id"].astype(str), columns="d_num", values=column, aggfunc="first"
    )
    return table.sort_index()


# --- validation --------------------------------------------------------------------------


def _validation(
    test_windows: pd.DataFrame,
    calibration: pd.DataFrame,
    paths: Mapping[str, list[lt.FoldPaths]],
    kalman: KalmanForecaster,
) -> pd.DataFrame:
    rows = []
    for key, group in test_windows.groupby(["model", "window"]):
        model, window = (str(part) for part in key)
        group = group.reset_index(drop=True)
        actual = group["actual"].to_numpy()
        forecast = group["forecast"].to_numpy()
        segments = group["segment"].to_numpy(dtype=str)
        by_fold = {fp.fold: fp for fp in paths[str(model)]}
        for alpha in ALPHAS:
            levels: dict[str, NDArray[np.float64]] = {}
            q = lt.lookup_quantile(calibration, str(model), int(window), segments, alpha)
            levels["empirical (primary)"] = np.maximum(
                forecast + lt.empirical_safety_stock(forecast, q), 0.0
            )
            contrast = np.zeros(len(group))
            gauss = np.full(len(group), np.nan)
            for fkey, idx in group.groupby(["fold", "offset"]).groups.items():
                fold, offset = (str(part) for part in fkey)  # type: ignore[attr-defined]
                fp = by_fold[str(fold)]
                order = pd.Index(fp.ids).get_indexer(group.loc[idx, "id"])
                contrast[idx] = lt.sum_of_daily_quantiles(fp, alpha, int(offset), int(window))[
                    order
                ]
                if model == "kalman_ll_s7":
                    fit = kalman.cache[(str(fold), "ll_s7", "skip", None)]
                    mean, var = lt.kalman_window_moments(fit, int(offset), int(window))
                    gauss[idx] = lt.gaussian_window_quantile(mean, var, alpha)[order]
            levels["sum of daily quantiles (contrast)"] = contrast
            if model == "kalman_ll_s7":
                levels["Kalman cumulative Gaussian"] = gauss
            for method, level in levels.items():
                for segment in ("all", *SEGMENTS):
                    keep = np.ones(len(group), bool) if segment == "all" else segments == segment
                    if not keep.any():
                        continue
                    rows.append(
                        {
                            "model": model,
                            "window": int(window),
                            "alpha": alpha,
                            "method": method,
                            "segment": segment,
                            "coverage": float((actual[keep] <= level[keep]).mean()),
                            "pinball": lt.window_pinball(actual[keep], level[keep], alpha),
                            "n_windows": int(keep.sum()),
                        }
                    )
    return pd.DataFrame(rows)


def _verdicts(validation: pd.DataFrame) -> pd.DataFrame:
    primary = validation[validation["method"] == "empirical (primary)"]
    rows = []
    for vkey, group in primary.groupby(["model", "window", "alpha"]):
        model, window_text, alpha_text = (str(part) for part in vkey)
        window, alpha = int(window_text), float(alpha_text)
        overall = float(group.loc[group["segment"] == "all", "coverage"].iloc[0])
        for _, row in group[group["segment"] != "all"].iterrows():
            checked = any(np.isclose(alpha, a) for a in CHECK_ALPHAS)
            ok = abs(overall - alpha) <= TOL_OVERALL and abs(row["coverage"] - alpha) <= TOL_SEGMENT
            rows.append(
                {
                    "model": model,
                    "window": int(window),
                    "alpha": alpha,
                    "segment": row["segment"],
                    "overall_coverage": overall,
                    "segment_coverage": row["coverage"],
                    "status": ("validated" if ok else "not validated")
                    if checked
                    else "not checked",
                }
            )
    return pd.DataFrame(rows)


# --- simulation ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Replay:
    """Inputs shared by every simulated policy."""

    ids: NDArray[np.str_]
    first_day: int
    n_days: int
    demand: NDArray[np.float64]
    start_stock: NDArray[np.float64]
    fold_of_day: NDArray[np.int64]
    fold_names: list[str]
    fold_origins: list[int]
    segments: NDArray[np.str_]
    stockout_block: NDArray[np.bool_]


def _replay(
    sales: pd.DataFrame, stockout: pd.DataFrame, test_paths: Sequence[lt.FoldPaths]
) -> Replay:
    origins = [fp.origin for fp in test_paths]
    first = origins[0] + 1
    n_days = len(origins) * lt.HORIZON
    ids = test_paths[0].ids
    days = list(range(first, first + n_days))
    demand = sales.loc[list(ids), days].to_numpy(dtype=np.float64)
    history = sales.loc[list(ids), list(range(first - 28, first))].to_numpy(dtype=np.float64)
    start = np.round(history.mean(axis=1) * START_COVER_DAYS)
    flags = stockout.loc[list(ids), days].to_numpy(dtype=bool)
    block = flags.reshape(len(ids), len(origins), lt.HORIZON).any(axis=2)
    segments = np.column_stack([fp.segments for fp in test_paths])
    return Replay(
        ids,
        first,
        n_days,
        demand,
        start,
        np.arange(n_days) // lt.HORIZON,
        [fp.fold for fp in test_paths],
        origins,
        segments,
        block,
    )


def _window_forecast(fp: lt.FoldPaths, offset: int, window: int) -> NDArray[np.float64]:
    path = lt.extend_paths(fp.point, offset + window)
    return path[:, offset : offset + window].sum(axis=1)


def _policy_runs(
    replay: Replay,
    sales: pd.DataFrame,
    test_paths: Mapping[str, list[lt.FoldPaths]],
    calibration: pd.DataFrame,
) -> list[tuple[dict[str, Any], Any]]:
    runs: list[tuple[dict[str, Any], Any]] = []
    n_reviews = replay.n_days // REVIEW
    for lead in LEADS:
        window = lead + REVIEW
        for model in MODELS:
            paths = test_paths[model]
            for alpha in ALPHAS:
                levels = np.zeros((len(replay.ids), n_reviews))
                for k in range(n_reviews):
                    fold = (k * REVIEW) // lt.HORIZON
                    offset = (k * REVIEW) % lt.HORIZON
                    f = _window_forecast(paths[fold], offset, window)
                    q = lt.lookup_quantile(
                        calibration, model, window, replay.segments[:, fold], alpha
                    )
                    levels[:, k] = np.maximum(f + lt.empirical_safety_stock(f, q), 0.0)
                result = simulate_order_up_to(
                    replay.demand, levels, replay.start_stock, lead, REVIEW
                )
                runs.append(
                    (
                        {"policy": "order-up-to", "model": model, "lead": lead, "setting": alpha},
                        result,
                    )
                )
                points = np.zeros_like(replay.demand)
                quantities = np.zeros_like(replay.demand)
                for day in range(replay.n_days):
                    fold, offset = day // lt.HORIZON, day % lt.HORIZON
                    f_lead = _window_forecast(paths[fold], offset, lead)
                    q = lt.lookup_quantile(
                        calibration, model, lead, replay.segments[:, fold], alpha
                    )
                    points[:, day] = f_lead + lt.empirical_safety_stock(f_lead, q)
                    quantities[:, day] = _window_forecast(paths[fold], offset, REVIEW)
                result = simulate_reorder_point(
                    replay.demand, points, quantities, replay.start_stock, lead
                )
                runs.append(
                    (
                        {"policy": "reorder-point", "model": model, "lead": lead, "setting": alpha},
                        result,
                    )
                )
        for buffer in BUFFERS:
            levels = np.zeros((len(replay.ids), n_reviews))
            for k in range(n_reviews):
                fold = (k * REVIEW) // lt.HORIZON
                origin = replay.fold_origins[fold]
                mean = (
                    sales.loc[list(replay.ids), list(range(origin - 27, origin + 1))]
                    .to_numpy()
                    .mean(axis=1)
                )
                levels[:, k] = buffer * mean * window
            result = simulate_order_up_to(replay.demand, levels, replay.start_stock, lead, REVIEW)
            runs.append(
                ({"policy": "retailer rule", "model": "-", "lead": lead, "setting": buffer}, result)
            )
    return runs


def _blocks(replay: Replay, runs: Sequence[tuple[dict[str, Any], Any]]) -> pd.DataFrame:
    """Per (run, fold, series) sums over each 28-day block."""
    rows = []
    for run_id, (meta, result) in enumerate(runs):
        for f, fold in enumerate(replay.fold_names):
            mask = np.zeros_like(replay.demand, dtype=bool)
            mask[:, f * lt.HORIZON : (f + 1) * lt.HORIZON] = True
            sums = summarise(result, REVIEW, mask)
            rows.append(
                pd.DataFrame(
                    {
                        "run": run_id,
                        **{k: v for k, v in meta.items()},
                        "fold": fold,
                        "id": replay.ids,
                        "segment": replay.segments[:, f],
                        "stockout_block": replay.stockout_block[:, f],
                        **sums,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


SUM_COLUMNS = (
    "demand",
    "sold",
    "stock_days",
    "days",
    "stockout_days",
    "cycles",
    "cycles_ok",
    "orders",
)


def _pooled(frame: pd.DataFrame) -> dict[str, float]:
    s = {c: float(frame[c].sum()) for c in SUM_COLUMNS}
    daily_demand = s["demand"] / s["days"] if s["days"] else np.nan
    avg_stock = s["stock_days"] / s["days"] if s["days"] else np.nan
    return {
        "fill_rate": s["sold"] / s["demand"] if s["demand"] else np.nan,
        "cycle_service": s["cycles_ok"] / s["cycles"] if s["cycles"] else np.nan,
        "stockout_day_share": s["stockout_days"] / s["days"] if s["days"] else np.nan,
        "avg_stock": avg_stock,
        "days_of_cover": avg_stock / daily_demand if daily_demand else np.nan,
        "orders_per_series_28d": s["orders"] / (s["days"] / lt.HORIZON) if s["days"] else np.nan,
    }


def _summary(blocks: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["policy", "model", "lead", "setting"]
    for key, group in blocks.groupby(keys, sort=False):
        for segment in ("all", *SEGMENTS):
            part = group if segment == "all" else group[group["segment"] == segment]
            if part.empty:
                continue
            rows.append({**dict(zip(keys, key, strict=True)), "segment": segment, **_pooled(part)})
    return pd.DataFrame(rows)


# --- matched-inventory comparison ---------------------------------------------------------


def _curve_from_sums(
    stock: NDArray[np.float64],
    days: NDArray[np.float64],
    sold: NDArray[np.float64],
    demand: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    with np.errstate(divide="ignore", invalid="ignore"):
        return stock / days, sold / demand


def _interp(
    x_points: NDArray[np.float64], y_points: NDArray[np.float64], x: NDArray[np.float64]
) -> NDArray[np.float64]:
    order = np.argsort(x_points)
    xs, ys = x_points[order], y_points[order]
    out = np.interp(x, xs, ys)
    return np.where((x < xs[0]) | (x > xs[-1]), np.nan, out)


def _family(blocks: pd.DataFrame, policy: str, model: str, lead: int) -> pd.DataFrame:
    return blocks[
        (blocks["policy"] == policy) & (blocks["model"] == model) & (blocks["lead"] == lead)
    ]


def compare_matched(
    blocks: pd.DataFrame,
    candidate: tuple[str, str],
    reference: tuple[str, str],
    lead: int,
    segment: str,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Fill-rate difference (candidate - reference) at the reference's stock levels."""
    cand = _family(blocks, candidate[0], candidate[1], lead)
    ref = _family(blocks, reference[0], reference[1], lead)
    if segment != "all":
        cand, ref = cand[cand["segment"] == segment], ref[ref["segment"] == segment]
    settings_c = sorted(cand["setting"].unique())
    settings_r = sorted(ref["setting"].unique())

    def per_series(
        frame: pd.DataFrame, settings: Sequence[float]
    ) -> dict[str, NDArray[np.float64]]:
        table = frame.groupby(["setting", "id"])[["stock_days", "days", "sold", "demand"]].sum()
        ids = sorted(frame["id"].unique())
        return {
            col: np.vstack([table.loc[s].reindex(ids)[col].fillna(0).to_numpy() for s in settings])
            for col in ("stock_days", "days", "sold", "demand")
        }

    ids = sorted(set(cand["id"]) & set(ref["id"]))
    cand, ref = cand[cand["id"].isin(ids)], ref[ref["id"].isin(ids)]
    pc, pr = per_series(cand, settings_c), per_series(ref, settings_r)

    def diff(weights: NDArray[np.float64]) -> NDArray[np.float64]:
        xc, yc = _curve_from_sums(
            pc["stock_days"] @ weights,
            pc["days"] @ weights,
            pc["sold"] @ weights,
            pc["demand"] @ weights,
        )
        xr, yr = _curve_from_sums(
            pr["stock_days"] @ weights,
            pr["days"] @ weights,
            pr["sold"] @ weights,
            pr["demand"] @ weights,
        )
        return _interp(xc, yc, xr) - yr

    base = diff(np.ones(len(ids)))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        draw = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)).astype(
            np.float64
        )
        d = diff(draw)
        boots.append(float(np.nanmean(d)) if np.isfinite(d).any() else np.nan)
    boot = np.array(boots)
    boot = boot[np.isfinite(boot)]
    fold_diffs = []
    for fold in sorted(cand["fold"].unique()):
        fc, fr = cand[cand["fold"] == fold], ref[ref["fold"] == fold]
        xc = fc.groupby("setting")["stock_days"].sum() / fc.groupby("setting")["days"].sum()
        yc = fc.groupby("setting")["sold"].sum() / fc.groupby("setting")["demand"].sum()
        xr = fr.groupby("setting")["stock_days"].sum() / fr.groupby("setting")["days"].sum()
        yr = fr.groupby("setting")["sold"].sum() / fr.groupby("setting")["demand"].sum()
        d = _interp(xc.to_numpy(), yc.to_numpy(), xr.to_numpy()) - yr.to_numpy()
        fold_diffs.append(float(np.nanmean(d)) if np.isfinite(d).any() else np.nan)
    folds = np.array([d for d in fold_diffs if np.isfinite(d)])
    mean_diff = float(np.nanmean(base)) if np.isfinite(base).any() else np.nan
    low, high = np.percentile(boot, [2.5, 97.5]) if boot.size else (np.nan, np.nan)
    spread = float(folds.std(ddof=1)) if folds.size > 1 else np.nan
    better_folds, worse_folds = int((folds > 0).sum()), int((folds < 0).sum())
    rule_better = better_folds > folds.size / 2 and folds.mean() > spread if folds.size else False
    rule_worse = worse_folds > folds.size / 2 and -folds.mean() > spread if folds.size else False
    verdict = (
        "better"
        if low > 0 and rule_better
        else "worse"
        if high < 0 and rule_worse
        else "no clear difference"
    )
    return {
        "candidate": f"{candidate[0]} ({candidate[1]})",
        "reference": f"{reference[0]} ({reference[1]})",
        "lead": lead,
        "segment": segment,
        "matched_points": int(np.isfinite(base).sum()),
        "fill_rate_gain": mean_diff,
        "ci_low": float(low),
        "ci_high": float(high),
        "folds_better": better_folds,
        "n_folds": int(folds.size),
        "verdict": verdict,
    }


def _comparisons(blocks: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    rows = []
    pairs = [
        (("order-up-to", "kalman_ll_s7"), ("retailer rule", "-")),
        (("order-up-to", "sba"), ("retailer rule", "-")),
        (("order-up-to", "kalman_ll_s7"), ("order-up-to", "sba")),
    ]
    for lead in LEADS:
        for candidate, reference in pairs:
            for segment in ("all", *SEGMENTS):
                rows.append(
                    compare_matched(blocks, candidate, reference, lead, segment, n_boot, seed)
                )
    return pd.DataFrame(rows)


# --- orchestration -------------------------------------------------------------------------


@dataclass(frozen=True)
class Backtests:
    """The study's forecasts per fold, with the recorded sales and stockout flags per day."""

    tune_paths: dict[str, list[lt.FoldPaths]]
    test_paths: dict[str, list[lt.FoldPaths]]
    sales: pd.DataFrame
    stockout: pd.DataFrame
    first_test: int
    last_day: int
    kalman: KalmanForecaster
    seconds: float


def backtests(panel: pd.DataFrame, config: PipelineConfig) -> Backtests:
    """Backtest Kalman LL+S7 and SBA (tuned per segment) on the tuning and test folds."""
    selection = ModelSelection()
    folds = make_folds(int(panel["d_num"].max()))
    tune_folds = [f for f in folds if f.kind == "tune"]
    test_folds = [f for f in folds if f.kind == "test"]
    if not tune_folds:
        raise ValueError("the study needs tuning folds; the panel is too short")
    first_test = test_folds[0].cutoff_day
    fold_kinds = {f.name: (f.kind, f.cutoff_day) for f in folds}
    start = time.perf_counter()
    sba_params = intermittent.tune(panel, config, "sba", tune_folds).params
    kalman = build_forecaster(selection.default)
    assert isinstance(kalman, KalmanForecaster)
    sba = build_forecaster("sba", params=sba_params)
    tune_run = run_backtest(panel, [kalman, sba], config, folds=tune_folds, quantiles=())
    test_run = run_backtest(panel, [kalman, sba], config, folds=test_folds, quantiles=ALPHAS)
    seconds = time.perf_counter() - start
    return Backtests(
        tune_paths={m: lt.fold_paths(tune_run.predictions, m, fold_kinds) for m in MODELS},
        test_paths={m: lt.fold_paths(test_run.predictions, m, fold_kinds, ALPHAS) for m in MODELS},
        sales=_matrix(panel, "sales"),
        stockout=_matrix(panel, "is_probable_stockout").astype(bool),
        first_test=first_test,
        last_day=int(panel["d_num"].max()),
        kalman=kalman,
        seconds=seconds,
    )


def run_study(
    panel: pd.DataFrame, config: PipelineConfig, n_boot: int = 2000, seed: int = 42
) -> InventoryStudy:
    """Run the pre-declared protocol."""
    timings: dict[str, float] = {}
    selection = ModelSelection()
    bt = backtests(panel, config)
    timings["forecast backtests, tuning + test folds (s)"] = bt.seconds

    start = time.perf_counter()
    sales, stockout, kalman = bt.sales, bt.stockout, bt.kalman
    first_test, last_day = bt.first_test, bt.last_day
    tune_paths, test_paths = bt.tune_paths, bt.test_paths
    windows = sorted({*LEADS, *(lead + REVIEW for lead in LEADS)})
    tune_windows = pd.concat(
        [
            lt.window_table(tune_paths[m], sales, stockout, OFFSETS, w, first_test, m)
            for m in MODELS
            for w in windows
        ],
        ignore_index=True,
    )
    test_windows = pd.concat(
        [
            lt.window_table(test_paths[m], sales, stockout, OFFSETS, lead + REVIEW, last_day, m)
            for m in MODELS
            for lead in LEADS
        ],
        ignore_index=True,
    )
    calibration = lt.calibrate(tune_windows, ALPHAS, first_test)
    validation = _validation(test_windows, calibration, test_paths, kalman)
    verdicts = _verdicts(validation)
    timings["calibration + validation (s)"] = time.perf_counter() - start

    start = time.perf_counter()
    replay = _replay(sales, stockout, test_paths["kalman_ll_s7"])
    runs = _policy_runs(replay, sales, test_paths, calibration)
    blocks = _blocks(replay, runs)
    simulated = _summary(blocks)
    sensitivity = _summary(blocks[~blocks["stockout_block"]])
    timings["simulation (s)"] = time.perf_counter() - start

    start = time.perf_counter()
    comparisons = _comparisons(blocks, n_boot, seed)
    timings["matched-inventory comparisons (s)"] = time.perf_counter() - start

    example = _examples(replay, test_paths["kalman_ll_s7"][-1], calibration, verdicts, runs)
    info = {
        "first_test_cutoff": first_test,
        "replay_days": f"{replay.first_day}-{replay.first_day + replay.n_days - 1}",
        "n_series": len(replay.ids),
        "calibration_windows": len(tune_windows),
        "test_windows": len(test_windows),
        "selection": selection.model_dump(),
    }
    return InventoryStudy(
        calibration,
        validation,
        verdicts,
        simulated,
        sensitivity,
        comparisons,
        example,
        timings,
        _peak_rss_mib(),
        info,
    )


def _examples(
    replay: Replay,
    last_paths: lt.FoldPaths,
    calibration: pd.DataFrame,
    verdicts: pd.DataFrame,
    runs: Sequence[tuple[dict[str, Any], Any]],
) -> list[dict[str, Any]]:
    """Illustrative recommendations at the last test-fold origin (one smooth, one intermittent)."""
    lead, alpha = 7, 0.95
    meta_result = next(
        r
        for m, r in runs
        if m["policy"] == "order-up-to"
        and m["model"] == "kalman_ll_s7"
        and m["lead"] == lead
        and m["setting"] == alpha
    )
    day = (len(replay.fold_names) - 1) * lt.HORIZON
    out = []
    for segment in ("smooth", "intermittent"):
        candidates = np.flatnonzero(last_paths.segments == segment)
        if candidates.size == 0:
            continue
        i = int(candidates[candidates.size // 2])
        status = verdicts[
            (verdicts["model"] == "kalman_ll_s7")
            & (verdicts["window"] == lead + REVIEW)
            & np.isclose(verdicts["alpha"], alpha)
            & (verdicts["segment"] == segment)
        ]["status"]
        q = float(
            lt.lookup_quantile(calibration, "kalman_ll_s7", lead + REVIEW, [segment], alpha)[0]
        )
        rec = recommend(
            series_id=str(last_paths.ids[i]),
            model="kalman_ll_s7",
            segment=segment,
            daily_forecast=lt.extend_paths(last_paths.point[i : i + 1], lead + REVIEW)[0],
            error_quantile=q,
            validated=bool(len(status)) and status.iloc[0] == "validated",
            # Start of the review day: yesterday's closing stock plus the order arriving today
            # (placed L days ago); still in transit are orders placed in the last L - 1 days.
            on_hand=float(meta_result.on_hand_end[i, day - 1] + meta_result.ordered[i, day - lead]),
            on_order=float(meta_result.ordered[i, day - lead + 1 : day].sum()),
            lead_time=lead,
            review=REVIEW,
            service_level=alpha,
        )
        out.append(rec.to_dict())
    return out


# --- report --------------------------------------------------------------------------------


def _fmt(value: object, digits: int = 3) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    number = float(value)  # type: ignore[arg-type]
    return "n/a" if not np.isfinite(number) else f"{number:.{digits}f}"


def _table(frame: pd.DataFrame, digits: int = 3) -> str:
    headers = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(_fmt(v, digits) for v in row) + " |")
    return "\n".join(lines)


def render(study: InventoryStudy, provenance: Mapping[str, str]) -> str:
    """Markdown report; every number comes from `study`."""
    v = study.validation
    primary_overall = (
        v[(v["segment"] == "all")]
        .pivot_table(index=["model", "window", "alpha"], columns="method", values="coverage")
        .reset_index()
    )
    seg_cov = (
        v[v["method"] == "empirical (primary)"]
        .pivot_table(index=["model", "window", "alpha"], columns="segment", values="coverage")
        .reset_index()
    )
    checked = study.verdicts[study.verdicts["status"] != "not checked"]
    verdict_table = checked.pivot_table(
        index=["model", "window", "alpha"], columns="segment", values="status", aggfunc="first"
    ).reset_index()
    sim_all = study.simulated[study.simulated["segment"] == "all"].drop(columns=["segment"])
    sens_all = study.sensitivity[study.sensitivity["segment"] == "all"].drop(columns=["segment"])
    out_seg = study.simulated[
        (study.simulated["policy"] != "reorder-point") & (study.simulated["segment"] != "all")
    ]
    seg_view = out_seg.pivot_table(
        index=["policy", "model", "lead", "setting"], columns="segment", values="fill_rate"
    ).reset_index()
    stock_view = out_seg.pivot_table(
        index=["policy", "model", "lead", "setting"], columns="segment", values="avg_stock"
    ).reset_index()
    lines = [
        "# Inventory policy study: lead-time calibration and SIMULATED outcomes",
        "",
        "Generated by `python -m inventra.inventory.study`; do not edit by hand. **All inventory",
        "outcomes are SIMULATED** on recorded M5 sales for Inventra's 500-series sample. They are",
        "not population-weighted, and they are not measurements of a real store.",
        "",
        "## Assumptions",
        "",
        "- Lost sales (no backorders); fixed, known lead time L in {2, 7} days; review every",
        "  7 days.",
        f"- Contiguous replay of days {study.info['replay_days']} (the six test windows back",
        "  to back); stock carries across folds.",
        f"- The same starting stock for every policy: {START_COVER_DAYS} days of each series'",
        "  mean daily sales over the 28 days before the replay; nothing on order at the start.",
        "- Unlimited supplier capacity; case pack 1; no costs, so only trade-offs are reported.",
        "- Demand = recorded sales. Stockout-censored days are not corrected (see the sensitivity",
        "  section).",
        "- Forecasts are made at each fold origin and not refreshed within the 28 days. The",
        "  retailer rule uses the same information (its 28-day mean as of the same origin).",
        "- Model selection: Kalman LL+S7 is the default for every segment (models.selection); SBA",
        "  is evaluated beside it. LightGBM is not in this study.",
        "- **Daily forecast bands are never used as safety stock.**",
        "",
        "## Provenance",
        "",
        _table(
            pd.DataFrame(
                {"item": list(provenance), "value": [f"`{x}`" for x in provenance.values()]}
            )
        ),
        "",
        "## 1. Forecast accuracy",
        "",
        "Not repeated here; see [baselines.md](baselines.md), [kalman.md](kalman.md) and",
        "[lightgbm.md](lightgbm.md). Forecast accuracy and inventory outcomes are separate",
        "questions: a better forecast does not by itself imply better simulated service or stock.",
        "",
        "## 2. Lead-time demand calibration (test folds)",
        "",
        "The window is W = L + 7 days. Coverage is the share of windows whose recorded demand was",
        "at or below the stocking level (target = alpha). Calibration used tuning-fold windows",
        f"only ({study.info['calibration_windows']} windows, all ending by day "
        f"{study.info['first_test_cutoff']}); {study.info['test_windows']} test windows were",
        "scored.",
        "",
        "Coverage over all series, by method:",
        "",
        _table(primary_overall),
        "",
        "Empirical (primary) coverage by segment:",
        "",
        _table(seg_cov),
        "",
        f"Validation of the primary method (|coverage - alpha| <= {TOL_OVERALL} over all",
        f"series and <= {TOL_SEGMENT} within the segment, checked at alpha = 0.90 and 0.95):",
        "",
        _table(verdict_table),
        "",
        "Recommendations for a (model, window, segment, alpha) that is 'not validated' carry the",
        "warning 'uncertainty not validated'.",
        "",
        "## 3. SIMULATED inventory outcomes (all series)",
        "",
        "setting = alpha for the model policies, and the buffer b for the retailer rule.",
        "",
        _table(sim_all),
        "",
        "Fill rate by segment:",
        "",
        _table(seg_view),
        "",
        "Average stock (units per series per day) by segment:",
        "",
        _table(stock_view),
        "",
        "## 4. Policy comparison at matched average inventory (SIMULATED)",
        "",
        "Fill-rate gain = candidate minus reference, with the candidate's fill rate",
        "interpolated at the reference's average stock levels (no extrapolation), averaged over",
        "matched points.",
        "The 95% interval comes from a paired bootstrap over series. 'Better' needs the interval",
        "above 0 AND the majority-of-folds rule.",
        "",
        _table(study.comparisons),
        "",
        "## 5. Censoring sensitivity (SIMULATED, all series)",
        "",
        "The same runs, excluding series-fold blocks that contain any probable-stockout day:",
        "",
        _table(sens_all),
        "",
        "## 6. Example recommendations (illustrative)",
        "",
        "Order-up-to with Kalman LL+S7, L = 7, alpha = 0.95, at the last test-fold origin, with",
        "stock taken from the simulation:",
        "",
        "```json",
        json.dumps(study.example, indent=2, default=str),
        "```",
        "",
        "## Runtime and memory",
        "",
        _table(
            pd.DataFrame(
                {
                    "phase": [*study.timings, "peak resident memory (MiB)"],
                    "value": [f"{v:.1f}" for v in study.timings.values()]
                    + [f"{study.peak_rss_mib:.0f}"],
                }
            )
        ),
        "",
        "## Limitations",
        "",
        "- SIMULATED on recorded (censored) sales; true demand on stockout days is unknown.",
        "- Calibration pools errors per segment, and the sqrt(F + 1) scaling is an assumption. The",
        "  tails at alpha = 0.98 rest on few windows.",
        "- Stale forecasts within each fold understate what a live, refreshed system would",
        "  achieve.",
        "- No costs, case packs or capacity limits; one 500-series sample and reused test folds.",
        "- Bootstrap intervals assume independent series and are likely optimistic.",
        "",
    ]
    return "\n".join(lines)


def calibration_export(study: InventoryStudy, dataset_hash: str) -> dict[str, Any]:
    """Calibration entries for serving, each with an explicit validation status.

    Only order-up-to windows (W = L + R) are exported, so a (model, segment, L, alpha) is
    *supported* exactly when it appears here. Segment statuses come from the pre-declared rule.
    The pooled "all" entry (the fallback for segments not seen in calibration) is judged on
    overall coverage alone. Statuses are "validated", "not_validated" or "not_checked"; the last
    applies to alpha values outside the checked set {0.90, 0.95}.
    """
    entries = []
    verdicts: dict[tuple[str, int, float, str], dict[str, Any]] = {
        (str(r["model"]), int(r["window"]), round(float(r["alpha"]), 4), str(r["segment"])): {
            str(k): v for k, v in r.items()
        }
        for r in study.verdicts.to_dict("records")
    }
    primary = study.validation[
        (study.validation["method"] == "empirical (primary)")
        & (study.validation["segment"] == "all")
    ]
    overall: dict[tuple[str, int, float], float] = {
        (str(r["model"]), int(r["window"]), round(float(r["alpha"]), 4)): float(r["coverage"])
        for r in primary.to_dict("records")
    }
    order_up_to_windows = {lead + REVIEW: lead for lead in LEADS}
    for record in study.calibration.to_dict("records"):
        window = int(record["window"])
        if window not in order_up_to_windows:
            continue
        alpha = round(float(record["alpha"]), 4)
        model, segment = str(record["model"]), str(record["segment"])
        cov_all = overall.get((model, window, alpha))
        checked = any(np.isclose(alpha, a) for a in CHECK_ALPHAS)
        if segment == lt.ALL_SEGMENTS:
            segment_cov = cov_all
            ok = cov_all is not None and abs(cov_all - alpha) <= TOL_OVERALL
        else:
            verdict = verdicts.get((model, window, alpha, segment))
            segment_cov = float(verdict["segment_coverage"]) if verdict else None
            ok = verdict is not None and verdict["status"] == "validated"
        status = ("validated" if ok else "not_validated") if checked else "not_checked"
        entries.append(
            {
                "model": model,
                "segment": segment,
                "lead_time_days": order_up_to_windows[window],
                "review_days": REVIEW,
                "window_days": window,
                "service_level": alpha,
                "error_quantile": float(record["q"]),
                "status": status,
                "overall_coverage": cov_all,
                "segment_coverage": segment_cov,
                "n_calibration_windows": int(record["n"]),
            }
        )
    return {
        "dataset_hash": dataset_hash,
        "source": "inventra.inventory.study (tuning-fold calibration, test-fold validation)",
        "rule": {
            "overall_tolerance": TOL_OVERALL,
            "segment_tolerance": TOL_SEGMENT,
            "checked_service_levels": list(CHECK_ALPHAS),
        },
        "scope": "500-series M5 sample (CA_1, TX_1, WI_1); recorded (censored) sales as demand",
        "entries": entries,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the study and write the report."""
    parser = argparse.ArgumentParser(description="Run the Step 6 inventory study.")
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("docs/results/inventory.md"))
    parser.add_argument(
        "--export-calibration", type=Path, help="also write the serving calibration JSON here"
    )
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        panel = pd.read_parquet(args.panel)
    except (FileNotFoundError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    manifest = args.panel.with_name(args.panel.name.replace(".parquet", ".manifest.json"))
    meta = json.loads(manifest.read_text()) if manifest.is_file() else {}
    config = PipelineConfig(**meta["config"]) if "config" in meta else PipelineConfig()
    try:
        study = run_study(panel, config, args.bootstrap, args.seed)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    provenance = {
        "panel": args.panel.name,
        "dataset hash": str(meta.get("dataset_hash", "unknown")),
        "bootstrap": f"{args.bootstrap} resamples, seed {args.seed}",
        "generated": datetime.now(UTC).date().isoformat(),
        "command": "python -m inventra.inventory.study " + " ".join(argv or sys.argv[1:]),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render(study, provenance) + "\n")
    print(f"report: {args.report}")
    if args.export_calibration:
        exported = calibration_export(study, str(meta.get("dataset_hash", "unknown")))
        args.export_calibration.parent.mkdir(parents=True, exist_ok=True)
        args.export_calibration.write_text(json.dumps(exported, indent=2, sort_keys=True) + "\n")
        print(f"calibration: {args.export_calibration}")
    print(study.comparisons.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
