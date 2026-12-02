"""End-to-end tests for the backtest runner and the reference baselines."""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pytest

from conftest import STOCKOUT_RUN, TinyM5
from inventra.data.schemas import FLAG_COLUMNS
from inventra.evaluation.backtest import (
    DEFAULT_QUANTILES,
    FoldContext,
    NaiveForecaster,
    SeasonalNaiveForecaster,
    quantile_column,
    run_backtest,
    summarize,
    validate_forecast,
)
from inventra.evaluation.segments import segments_at_cutoff
from inventra.evaluation.splits import Fold

FOLD = Fold("test_x", "test", 56)


@dataclass
class SpyForecaster:
    """Records what the harness hands to a forecaster, then forecasts zero."""

    name: str = "spy"
    seen: list[tuple[pd.DataFrame, pd.DataFrame]] = field(default_factory=list)
    contexts: list[FoldContext] = field(default_factory=list)

    def forecast(
        self,
        history: pd.DataFrame,
        future: pd.DataFrame,
        quantiles: Sequence[float],
        context: FoldContext,
    ) -> pd.DataFrame:
        """Store the inputs and return all-zero forecasts."""
        self.seen.append((history, future))
        self.contexts.append(context)
        out = future[["id", "d_num"]].copy()
        out["point"] = 0.0
        for p in quantiles:
            out[quantile_column(p)] = 0.0
        return out


def test_both_baselines_run_on_every_fold(tiny_panel: pd.DataFrame, tiny_m5: TinyM5) -> None:
    """Naive and seasonal naive produce one forecast per series, day, fold and model."""
    result = run_backtest(
        tiny_panel, [NaiveForecaster(), SeasonalNaiveForecaster()], tiny_m5.config
    )
    n_series = tiny_panel["id"].nunique()
    assert len(result.folds) == 4
    assert len(result.predictions) == 2 * 4 * n_series * 28
    assert set(result.scores["model"]) == {"naive", "seasonal_naive"}
    assert set(result.scores["group_type"]) == {"all", "segment", "store_id", "cat_id"}
    summary = summarize(result.scores)
    overall = summary[summary["group_type"] == "all"].set_index("model")
    assert (overall["n_folds"] == 4).all()
    assert overall["wape_mean"].notna().all()


def test_forecasters_never_see_flags_future_sales_or_future_prices(
    tiny_panel: pd.DataFrame, tiny_m5: TinyM5
) -> None:
    """History ends at the cutoff with no flags; the future has no sales and a held price."""
    spy = SpyForecaster()
    run_backtest(tiny_panel, [spy], tiny_m5.config, folds=[FOLD])
    history, future = spy.seen[0]
    for frame in (history, future):
        assert not set(FLAG_COLUMNS) & set(frame.columns)
    assert int(history["d_num"].max()) == FOLD.cutoff_day
    assert "sales" not in history.columns and "target" in history.columns
    assert "sales" not in future.columns and "target" not in future.columns
    last_price = (
        history.dropna(subset=["sell_price"]).groupby("id", observed=True)["sell_price"].last()
    )
    held = future.groupby("id", observed=True)["sell_price"].agg(["min", "max"])
    for series_id, price in last_price.items():
        assert held.loc[series_id, "min"] == held.loc[series_id, "max"] == price


def test_seasonal_naive_repeats_the_last_week(tiny_panel: pd.DataFrame, tiny_m5: TinyM5) -> None:
    """For a steady series, day cutoff+h equals sales on the same weekday of the last week."""
    series = tiny_m5.kinds["smooth"]
    result = run_backtest(tiny_panel, [SeasonalNaiveForecaster()], tiny_m5.config, folds=[FOLD])
    preds = result.predictions[result.predictions["id"] == series].sort_values("d_num")
    sales = tiny_panel[tiny_panel["id"] == series].set_index("d_num")["sales"]
    expected = [
        float(sales[FOLD.cutoff_day - 6 + ((h - 1) % 7)]) for h in range(1, FOLD.horizon + 1)
    ]
    assert preds["point"].tolist() == expected


def test_forecasts_do_not_depend_on_the_test_window(
    tiny_panel: pd.DataFrame, tiny_m5: TinyM5
) -> None:
    """Leakage guard: rewriting every day after the cutoff leaves the forecasts unchanged."""
    models = [NaiveForecaster(), SeasonalNaiveForecaster()]
    first = run_backtest(tiny_panel, models, tiny_m5.config, folds=[FOLD]).predictions
    changed = tiny_panel.copy()
    changed.loc[changed["d_num"] > FOLD.cutoff_day, "sales"] = np.int16(50)
    second = run_backtest(changed, models, tiny_m5.config, folds=[FOLD]).predictions
    columns = ["point", *(quantile_column(p) for p in DEFAULT_QUANTILES)]
    pd.testing.assert_frame_equal(first[columns], second[columns])


def test_masked_test_days_are_not_scored(tiny_panel: pd.DataFrame, tiny_m5: TinyM5) -> None:
    """A wild actual on a masked (probable stockout) test day leaves every score unchanged."""
    series = tiny_m5.kinds["stockout"]
    day = STOCKOUT_RUN[0] + 1
    row = (tiny_panel["id"] == series) & (tiny_panel["d_num"] == day)
    assert bool(tiny_panel.loc[row, "is_unavailable"].iloc[0])
    models = [SeasonalNaiveForecaster()]
    first = run_backtest(tiny_panel, models, tiny_m5.config, folds=[FOLD]).scores
    changed = tiny_panel.copy()
    changed.loc[row, "sales"] = np.int16(999)
    second = run_backtest(changed, models, tiny_m5.config, folds=[FOLD]).scores
    pd.testing.assert_frame_equal(first, second)


def test_segment_groups_use_the_folds_own_cutoff(tiny_panel: pd.DataFrame, tiny_m5: TinyM5) -> None:
    """Scores per segment count exactly the series in each segment at the fold's cutoff."""
    result = run_backtest(tiny_panel, [NaiveForecaster()], tiny_m5.config, folds=[FOLD])
    scores = result.scores[result.scores["group_type"] == "segment"]
    train = tiny_panel[tiny_panel["d_num"] <= FOLD.cutoff_day]
    expected = segments_at_cutoff(train, FOLD.cutoff_day)["segment"].astype(str).value_counts()
    counts = scores.set_index("group")["n_series"].astype(int).to_dict()
    assert counts == expected.to_dict()


def test_validate_forecast_rejects_bad_output() -> None:
    """Missing rows, negative values and crossing quantiles are all refused."""
    future = pd.DataFrame({"id": ["a", "a"], "d_num": [1, 2]})
    good = future.assign(point=1.0, **{"q0.5": 1.0, "q0.9": 2.0})
    validate_forecast(good, future, [0.5, 0.9], "m")
    with pytest.raises(ValueError, match="do not match"):
        validate_forecast(good.iloc[:1], future, [0.5, 0.9], "m")
    with pytest.raises(ValueError, match="non-negative"):
        validate_forecast(good.assign(point=-1.0), future, [0.5, 0.9], "m")
    with pytest.raises(ValueError, match="cross"):
        validate_forecast(good.assign(**{"q0.9": 0.5}), future, [0.5, 0.9], "m")


def test_context_segments_come_from_the_training_window(
    tiny_panel: pd.DataFrame, tiny_m5: TinyM5
) -> None:
    """The fold context gives each series its segment at the fold's cutoff, nothing else."""
    spy = SpyForecaster()
    run_backtest(tiny_panel, [spy], tiny_m5.config, folds=[FOLD])
    context = spy.contexts[0]
    train = tiny_panel[tiny_panel["d_num"] <= FOLD.cutoff_day]
    expected = segments_at_cutoff(train, FOLD.cutoff_day).set_index("id")["segment"]
    assert context.fold == FOLD
    assert dict(context.segments) == {str(k): str(v) for k, v in expected.items()}
