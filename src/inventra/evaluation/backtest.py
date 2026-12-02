"""Rolling-origin backtest runner with naive and seasonal-naive reference baselines.

For each fold the runner:

1. splits the panel at the cutoff (training rows are checked to end at the cutoff);
2. recomputes availability masks on the training window only, and takes full-history flags for
   the test window, used for scoring only (`inventra.evaluation.masks`);
3. classifies each series' demand segment from the training window only
   (`inventra.evaluation.segments`);
4. hands each forecaster a history frame (no flags; `target` = sales, missing on masked days)
   and a future frame (no sales, no flags; calendar, events and SNAP as known in advance; the
   last observed price held flat, because future prices are not known at the origin);
5. validates the forecasts and scores them on unmasked test days, overall and by segment,
   store and category.

The two reference baselines exist to prove the harness end to end and to anchor later
comparisons. Their intervals are empirical residual quantiles from the last 364 training days,
the same for every horizon. They are reference intervals, not a tuned probabilistic model.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from inventra.config import PipelineConfig, Settings
from inventra.evaluation import metrics
from inventra.evaluation.masks import (
    FoldMasks,
    assert_no_flag_columns,
    fold_masks,
    history_frame,
    strip_flags,
)
from inventra.evaluation.segments import segments_at_cutoff
from inventra.evaluation.splits import Fold, LeakageError, assert_no_leakage, make_folds, split_fold

DEFAULT_QUANTILES: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.8, 0.9, 0.95, 0.98)
RESIDUAL_WINDOW = 364
GROUP_TYPES: tuple[str, ...] = ("all", "segment", "store_id", "cat_id")


def quantile_column(p: float) -> str:
    """Column name for the p-quantile forecast, e.g. 0.9 -> 'q0.9'."""
    return f"q{p:g}"


class Forecaster(Protocol):
    """Anything that turns a fold's history into forecasts for its future rows."""

    @property
    def name(self) -> str:
        """Model name used in predictions and scores."""
        ...

    def forecast(
        self, history: pd.DataFrame, future: pd.DataFrame, quantiles: Sequence[float]
    ) -> pd.DataFrame:
        """Return one row per future (id, d_num) with `point` and one column per quantile."""
        ...


def _target_matrix(history: pd.DataFrame) -> tuple[NDArray[np.str_], NDArray[np.float64]]:
    ordered = history.sort_values(["id", "d_num"], kind="stable")
    ids = pd.unique(ordered["id"].astype("str").to_numpy()).astype(str)
    values = ordered["target"].to_numpy(dtype=np.float64)
    if len(ids) == 0 or values.size % len(ids):
        raise ValueError("history must have the same number of days for every series")
    return ids, values.reshape(len(ids), -1)


def _last_observed(values: NDArray[np.float64]) -> NDArray[np.float64]:
    valid = ~np.isnan(values)
    has = valid.any(axis=1)
    last = values.shape[1] - 1 - np.argmax(valid[:, ::-1], axis=1)
    picked = values[np.arange(values.shape[0]), last]
    return np.where(has, picked, 0.0)


def _residual_quantiles(
    values: NDArray[np.float64], lag: int, quantiles: Sequence[float]
) -> NDArray[np.float64]:
    window = values[:, -RESIDUAL_WINDOW:]
    if window.shape[1] <= lag or not quantiles:
        return np.zeros((values.shape[0], len(quantiles)))
    residuals = window[:, lag:] - window[:, :-lag]
    out = np.zeros((values.shape[0], len(quantiles)))
    usable = (~np.isnan(residuals)).any(axis=1)
    if usable.any():
        out[usable] = np.nanquantile(residuals[usable], list(quantiles), axis=1).T
    return out


def _forecast_frame(
    ids: NDArray[np.str_],
    future: pd.DataFrame,
    point_by_day: NDArray[np.float64],
    residual_q: NDArray[np.float64],
    quantiles: Sequence[float],
) -> pd.DataFrame:
    """Assemble forecasts; `point_by_day` is (series, horizon) aligned with sorted future days."""
    days = np.sort(future["d_num"].unique())
    if point_by_day.shape != (len(ids), len(days)):
        raise ValueError("point forecasts do not match the future frame")
    out = pd.DataFrame(
        {
            "id": np.repeat(ids, len(days)),
            "d_num": np.tile(days, len(ids)).astype(np.int16),
            "point": point_by_day.reshape(-1),
        }
    )
    for index, p in enumerate(quantiles):
        shifted = point_by_day + residual_q[:, [index]]
        out[quantile_column(p)] = np.clip(shifted, 0.0, None).reshape(-1)
    return out


@dataclass(frozen=True)
class NaiveForecaster:
    """Every future day equals the last observed (unmasked) training value."""

    name: str = "naive"

    def forecast(
        self, history: pd.DataFrame, future: pd.DataFrame, quantiles: Sequence[float]
    ) -> pd.DataFrame:
        """Last observed value, with lag-1 residual quantiles."""
        ids, values = _target_matrix(history)
        horizon = future["d_num"].nunique()
        point = np.repeat(_last_observed(values)[:, None], horizon, axis=1)
        return _forecast_frame(
            ids, future, point, _residual_quantiles(values, 1, quantiles), quantiles
        )


@dataclass(frozen=True)
class SeasonalNaiveForecaster:
    """Every future day equals the last observed value on the same weekday.

    If that day was masked, earlier weeks are tried (up to 52); if none is observed, the last
    observed value of any day is used, and 0 if the series has none.
    """

    name: str = "seasonal_naive"
    season: int = metrics.SEASON
    max_weeks: int = 52

    def forecast(
        self, history: pd.DataFrame, future: pd.DataFrame, quantiles: Sequence[float]
    ) -> pd.DataFrame:
        """Same-weekday value, with lag-`season` residual quantiles."""
        ids, values = _target_matrix(history)
        horizon = future["d_num"].nunique()
        fallback = _last_observed(values)
        weeks = min(self.max_weeks, values.shape[1] // self.season)
        slots = np.repeat(fallback[:, None], self.season, axis=1)
        if weeks > 0:
            tail = values[:, -weeks * self.season :].reshape(len(ids), weeks, self.season)
            valid = ~np.isnan(tail)
            last = weeks - 1 - np.argmax(valid[:, ::-1, :], axis=1)
            picked = np.take_along_axis(tail, last[:, None, :], axis=1)[:, 0, :]
            slots = np.where(valid.any(axis=1), picked, slots)
        point = slots[:, np.arange(horizon) % self.season]
        return _forecast_frame(
            ids, future, point, _residual_quantiles(values, self.season, quantiles), quantiles
        )


def future_frame(test: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Test rows as forecasters see them: no sales, no flags, last observed price held flat."""
    future = strip_flags(test).drop(columns=["sales"])
    last_price = (
        history.dropna(subset=["sell_price"])
        .sort_values(["id", "d_num"], kind="stable")
        .groupby("id", observed=True)["sell_price"]
        .last()
    )
    future["sell_price"] = (
        future["id"].astype("str").map(last_price.rename(index=str)).astype("float32")
    )
    assert_no_flag_columns(future, "forecaster future")
    return future


def validate_forecast(
    forecast: pd.DataFrame, future: pd.DataFrame, quantiles: Sequence[float], model: str
) -> pd.DataFrame:
    """Check keys, completeness, non-negativity and quantile order; return sorted forecasts."""
    needed = ["id", "d_num", "point", *(quantile_column(p) for p in quantiles)]
    missing = [name for name in needed if name not in forecast.columns]
    if missing:
        raise ValueError(f"{model}: forecast is missing columns {missing}")
    out = forecast[needed].copy()
    out["id"] = out["id"].astype("str")
    out = out.sort_values(["id", "d_num"], kind="stable").reset_index(drop=True)
    keys = future[["id", "d_num"]].astype({"id": "str"})
    keys = keys.sort_values(["id", "d_num"], kind="stable").reset_index(drop=True)
    if len(out) != len(keys) or not (
        np.array_equal(out["id"].to_numpy(), keys["id"].to_numpy())
        and np.array_equal(out["d_num"].to_numpy(), keys["d_num"].to_numpy())
    ):
        raise ValueError(f"{model}: forecast rows do not match the future frame")
    values = out[needed[2:]].to_numpy(dtype=np.float64)
    if np.isnan(values).any() or (values < 0).any():
        raise ValueError(f"{model}: forecasts must be non-negative and not missing")
    if len(quantiles) > 1:
        q_values = values[:, 1:][:, np.argsort(quantiles)]
        if (np.diff(q_values, axis=1) < -1e-9).any():
            raise ValueError(f"{model}: quantile forecasts cross")
    return out


def _group_metrics(rows: pd.DataFrame, quantiles: Sequence[float]) -> dict[str, float]:
    scored = rows["scored"].to_numpy()
    y = rows["actual"].to_numpy(dtype=np.float64)
    f = rows["point"].to_numpy(dtype=np.float64)
    per_series = (
        rows.assign(abs_err=np.abs(y - f) * scored)
        .groupby("id", observed=True)
        .agg(abs_err=("abs_err", "sum"), n_scored=("scored", "sum"), scale=("scale", "first"))
    )
    defined = (per_series["n_scored"] > 0) & per_series["scale"].notna()
    series_mase = per_series.loc[defined, "abs_err"] / per_series.loc[defined, "n_scored"]
    series_mase = series_mase / per_series.loc[defined, "scale"]
    result: dict[str, float] = {
        "n_series": float(len(per_series)),
        "n_scored_days": float(scored.sum()),
        "wape": metrics.wape(y, f, scored),
        "bias": metrics.bias(y, f, scored),
        "mase": float(series_mase.mean()) if len(series_mase) else float("nan"),
        "n_mase_undefined": float((~defined).sum()),
    }
    losses = [metrics.pinball(y, rows[quantile_column(p)].to_numpy(), p, scored) for p in quantiles]
    result["pinball_mean"] = float(np.mean(losses)) if losses else float("nan")
    for p, loss in zip(quantiles, losses, strict=True):
        if p in (0.9, 0.95):
            result[f"pinball_{quantile_column(p)}"] = loss
    for level, (lo, hi) in {"50": (0.25, 0.75), "90": (0.05, 0.95)}.items():
        if lo in quantiles and hi in quantiles:
            lower = rows[quantile_column(lo)].to_numpy()
            upper = rows[quantile_column(hi)].to_numpy()
            result[f"coverage_{level}"] = metrics.coverage(y, lower, upper, scored)
            result[f"width_{level}"] = metrics.mean_width(lower, upper, scored)
    return result


@dataclass(frozen=True)
class FoldInfo:
    """Mask statistics for one fold, for reporting."""

    fold: str
    kind: str
    cutoff_day: int
    train_stockout_rate_recomputed: float
    train_stockout_rate_full_history: float
    test_scored_share: float


@dataclass(frozen=True)
class BacktestResult:
    """Row-level predictions, per-fold scores and per-fold mask statistics."""

    predictions: pd.DataFrame
    scores: pd.DataFrame
    folds: list[FoldInfo]


def run_backtest(
    panel: pd.DataFrame,
    forecasters: Sequence[Forecaster],
    config: PipelineConfig,
    folds: Sequence[Fold] | None = None,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
) -> BacktestResult:
    """Run every forecaster on every fold and score it on unmasked test days."""
    n_days = int(panel["d_num"].max())
    chosen = (
        list(folds)
        if folds is not None
        else [fold for fold in make_folds(n_days) if fold.kind == "test"]
    )
    prediction_parts: list[pd.DataFrame] = []
    score_rows: list[dict[str, Any]] = []
    infos: list[FoldInfo] = []
    for fold in chosen:
        train, test = split_fold(panel, fold)
        masks = fold_masks(train, test, fold, config)
        history = history_frame(train, masks)
        future = future_frame(test, history)
        assert_no_leakage(history, fold, "forecaster history")
        if "target" in future.columns or "sales" in future.columns:
            raise LeakageError("future frame must not contain sales")
        segments = segments_at_cutoff(train, fold.cutoff_day).set_index("id")["segment"]
        scale = _scales(history)
        infos.append(_fold_info(fold, train, masks))
        base = test[["id", "store_id", "cat_id", "d_num", "sales"]].astype(
            {"id": "str", "store_id": "str", "cat_id": "str"}
        )
        base = base.rename(columns={"sales": "actual"})
        base["scored"] = ~masks.test_unavailable
        base = base.sort_values(["id", "d_num"], kind="stable").reset_index(drop=True)
        base["segment"] = base["id"].map(segments.astype("str"))
        base["scale"] = base["id"].map(scale)
        for forecaster in forecasters:
            raw = forecaster.forecast(history.copy(), future.copy(), quantiles)
            forecast = validate_forecast(raw, future, quantiles, forecaster.name)
            rows = pd.concat([base, forecast.drop(columns=["id", "d_num"])], axis=1)
            rows.insert(0, "model", forecaster.name)
            rows.insert(1, "fold", fold.name)
            prediction_parts.append(rows)
            for group_type in GROUP_TYPES:
                grouped = (
                    [("all", rows)]
                    if group_type == "all"
                    else list(rows.groupby(group_type, observed=True))
                )
                for group, subset in grouped:
                    score_rows.append(
                        {
                            "model": forecaster.name,
                            "fold": fold.name,
                            "fold_kind": fold.kind,
                            "cutoff_day": fold.cutoff_day,
                            "group_type": group_type,
                            "group": str(group),
                            **_group_metrics(subset, quantiles),
                        }
                    )
    predictions = (
        pd.concat(prediction_parts, ignore_index=True) if prediction_parts else (pd.DataFrame())
    )
    return BacktestResult(predictions, pd.DataFrame(score_rows), infos)


def _scales(history: pd.DataFrame) -> pd.Series:
    ids, values = _target_matrix(history)
    return pd.Series(
        [metrics.seasonal_naive_scale(row) for row in values], index=ids, dtype="float64"
    )


def _fold_info(fold: Fold, train: pd.DataFrame, masks: FoldMasks) -> FoldInfo:
    full_rate = float(train["is_probable_stockout"].mean()) if len(train) else 0.0
    return FoldInfo(
        fold=fold.name,
        kind=fold.kind,
        cutoff_day=fold.cutoff_day,
        train_stockout_rate_recomputed=masks.train_stockout_rate,
        train_stockout_rate_full_history=full_rate,
        test_scored_share=float((~masks.test_unavailable).mean()),
    )


def summarize(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of each metric across folds, per model and group."""
    metric_columns = [
        name
        for name in scores.columns
        if name not in {"model", "fold", "fold_kind", "cutoff_day", "group_type", "group"}
    ]
    grouped = scores.groupby(["model", "group_type", "group"], observed=True)[metric_columns]
    summary = grouped.agg(["mean", "std"])
    summary.columns = ["_".join(str(part) for part in column) for column in summary.columns]
    summary["n_folds"] = scores.groupby(["model", "group_type", "group"], observed=True).size()
    return summary.reset_index()


def _load_config(panel_path: Path) -> PipelineConfig:
    manifest_path = panel_path.with_name(panel_path.name.replace(".parquet", ".manifest.json"))
    if manifest_path.is_file():
        return PipelineConfig(**json.loads(manifest_path.read_text())["config"])
    return PipelineConfig()


def _find_panel(settings: Settings) -> Path:
    panels = sorted(settings.processed_dir.glob("m5_panel_*.parquet"))
    if len(panels) != 1:
        raise FileNotFoundError(
            f"expected exactly one m5_panel_*.parquet in {settings.processed_dir}, "
            f"found {len(panels)}; pass --panel"
        )
    return panels[0]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the reference baselines over the test folds and print a summary."""
    parser = argparse.ArgumentParser(description="Backtest the reference baselines.")
    parser.add_argument("--panel", type=Path, help="prepared panel parquet")
    parser.add_argument("--folds", choices=["test", "tune", "all"], default="test")
    args = parser.parse_args(argv)
    try:
        panel_path = args.panel or _find_panel(Settings())
        panel = pd.read_parquet(panel_path)
    except (FileNotFoundError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    folds = [
        fold
        for fold in make_folds(int(panel["d_num"].max()))
        if args.folds == "all" or fold.kind == args.folds
    ]
    result = run_backtest(
        panel, [NaiveForecaster(), SeasonalNaiveForecaster()], _load_config(panel_path), folds
    )
    print(f"panel: {panel_path}")
    print("REFERENCE BASELINES - harness check, not a model comparison")
    for info in result.folds:
        print(
            f"fold={info.fold} cutoff={info.cutoff_day} "
            f"train_stockout_recomputed={info.train_stockout_rate_recomputed:.4f} "
            f"train_stockout_full_history={info.train_stockout_rate_full_history:.4f} "
            f"test_scored_share={info.test_scored_share:.4f}"
        )
    summary = summarize(result.scores)
    columns = [
        "model",
        "group_type",
        "group",
        "n_folds",
        "n_series_mean",
        "wape_mean",
        "wape_std",
        "mase_mean",
        "bias_mean",
        "pinball_mean_mean",
        "coverage_50_mean",
        "coverage_90_mean",
        "n_mase_undefined_mean",
    ]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary[columns].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
