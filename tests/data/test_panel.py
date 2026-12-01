"""Tests for melting wide sales into the daily panel and joining calendar and prices."""

import numpy as np
import pandas as pd
import pytest

from conftest import (
    EVENT_DAY_INDEX,
    FIRST_WEEK,
    MISSING_PRICE_WEEK_INDEX,
    SALES_DAYS,
    TinyM5,
)
from inventra.data.m5_io import iter_sales_chunks, read_calendar, read_prices
from inventra.data.panel import build_panel


@pytest.fixture
def panel(tiny_m5: TinyM5) -> pd.DataFrame:
    """The panel built from every tiny series."""
    calendar = read_calendar(tiny_m5.calendar_path)
    sales = pd.concat(
        [chunk.astype({"id": "str"}) for chunk in iter_sales_chunks(tiny_m5.sales_path, 7)],
        ignore_index=True,
    )
    prices = read_prices(tiny_m5.prices_path, sales[["store_id", "item_id"]])
    return build_panel(sales, calendar, prices)


def test_rows_are_series_times_days_without_gaps(panel: pd.DataFrame) -> None:
    """There is exactly one row per series per day, with consecutive dates."""
    assert len(panel) == 24 * SALES_DAYS
    assert not panel.duplicated(["id", "date"]).any()
    for _, group in panel.groupby("id", observed=True):
        steps = group["date"].diff().dropna()
        assert (steps == pd.Timedelta(days=1)).all()
        assert len(group) == SALES_DAYS


def test_known_event_day_is_joined(panel: pd.DataFrame) -> None:
    """The SuperBowl row in the calendar lands on the matching date for every series."""
    event_date = pd.Timestamp("2011-01-29") + pd.Timedelta(days=EVENT_DAY_INDEX)
    rows = panel[panel["date"] == event_date]
    assert set(rows["event_name_1"].astype(str)) == {"SuperBowl"}
    assert panel.loc[panel["date"] != event_date, "event_name_1"].ne("SuperBowl").all()


def test_snap_is_taken_from_the_rows_state(panel: pd.DataFrame) -> None:
    """On 2011-02-05 only CA has SNAP and on 2011-02-12 only TX, so snap follows state_id."""
    for day, state in (("2011-02-05", "CA"), ("2011-02-12", "TX")):
        rows = panel[panel["date"] == pd.Timestamp(day)]
        expected = (rows["state_id"].astype(str) == state).astype(np.int8)
        assert rows["snap"].tolist() == expected.tolist()


def test_price_is_missing_only_on_the_deleted_week(panel: pd.DataFrame, tiny_m5: TinyM5) -> None:
    """A week with no price row keeps sell_price null; nothing is imputed."""
    missing_week = FIRST_WEEK + MISSING_PRICE_WEEK_INDEX
    target = panel["id"].astype(str) == tiny_m5.kinds["missing_price"]
    on_week = panel["wm_yr_wk"] == missing_week
    assert panel.loc[target & on_week, "sell_price"].isna().all()
    assert panel.loc[~(target & on_week), "sell_price"].notna().all()


def test_sales_values_match_the_wide_input(panel: pd.DataFrame, tiny_m5: TinyM5) -> None:
    """Melting preserves every sales value exactly."""
    wide = tiny_m5.sales_wide.sort_values("id").reset_index(drop=True)
    expected = wide[[f"d_{day}" for day in range(1, SALES_DAYS + 1)]].to_numpy().reshape(-1)
    assert np.array_equal(panel["sales"].to_numpy(), expected)
    assert panel["sales"].dtype == "int16"
    assert panel["snap"].dtype == "int8"
    assert panel["sell_price"].dtype == "float32"
