"""Tests for the pre-launch, unpriced and probable-stockout flags."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from conftest import LATE_LAUNCH_DAYS, STOCKOUT_RUN, TinyM5
from inventra.config import PipelineConfig
from inventra.data.availability import add_availability_flags, probable_stockout_mask
from inventra.data.m5_io import iter_sales_chunks, read_calendar, read_prices
from inventra.data.panel import build_panel
from inventra.data.schemas import FLAG_COLUMNS


@pytest.fixture
def flagged(tiny_m5: TinyM5) -> pd.DataFrame:
    """The tiny panel with availability flags."""
    sales = pd.concat(
        [chunk.astype({"id": "str"}) for chunk in iter_sales_chunks(tiny_m5.sales_path, 7)],
        ignore_index=True,
    )
    prices = read_prices(tiny_m5.prices_path, sales[["store_id", "item_id"]])
    panel = build_panel(sales, read_calendar(tiny_m5.calendar_path), prices)
    return add_availability_flags(panel, tiny_m5.config)


def _series(frame: pd.DataFrame, series_id: str) -> pd.DataFrame:
    return frame[frame["id"].astype(str) == series_id].reset_index(drop=True)


def test_long_zero_run_on_fast_seller_is_flagged(flagged: pd.DataFrame, tiny_m5: TinyM5) -> None:
    """The 30-day gap in a series that sells every day is flagged on exactly those days."""
    rows = _series(flagged, tiny_m5.kinds["stockout"])
    expected = np.zeros(len(rows), dtype=bool)
    expected[STOCKOUT_RUN[0] : STOCKOUT_RUN[1]] = True
    assert np.array_equal(rows["is_probable_stockout"].to_numpy(), expected)


@pytest.mark.parametrize("kind", ["intermittent", "lumpy", "erratic", "smooth"])
def test_normal_gaps_are_not_flagged(flagged: pd.DataFrame, tiny_m5: TinyM5, kind: str) -> None:
    """Regular short gaps in intermittent and lumpy demand are demand, not stockouts."""
    rows = _series(flagged, tiny_m5.kinds[kind])
    assert not rows["is_probable_stockout"].any()


def test_leading_zeros_are_prelaunch_not_stockout(flagged: pd.DataFrame, tiny_m5: TinyM5) -> None:
    """Zeros before the first sale are pre-launch; a never-selling series is all pre-launch."""
    late = _series(flagged, tiny_m5.kinds["late_launch"])
    assert late["is_prelaunch"].tolist() == [True] * LATE_LAUNCH_DAYS + [False] * (
        len(late) - LATE_LAUNCH_DAYS
    )
    assert not late["is_probable_stockout"].any()
    never = _series(flagged, tiny_m5.kinds["never"])
    assert never["is_prelaunch"].all()
    assert not never["is_probable_stockout"].any()


def test_unpriced_and_unavailable_combine_flags(flagged: pd.DataFrame) -> None:
    """is_unpriced mirrors missing prices and is_unavailable is the OR of the three flags."""
    assert flagged["is_unpriced"].equals(flagged["sell_price"].isna())
    combined = flagged["is_prelaunch"] | flagged["is_unpriced"] | flagged["is_probable_stockout"]
    assert flagged["is_unavailable"].equals(combined)


def test_run_shorter_than_min_run_is_never_flagged() -> None:
    """Even an otherwise implausible gap is ignored when it is shorter than the minimum run."""
    sales = np.full(100, 9)
    sales[60:66] = 0
    flags = probable_stockout_mask(sales, min_run=7, window_days=56, threshold=1e-3)
    assert not flags.any()
    sales[60:67] = 0
    assert probable_stockout_mask(sales, min_run=7, window_days=56, threshold=1e-3)[60:67].all()


@settings(max_examples=60, deadline=None)
@given(
    data=st.lists(
        st.lists(st.integers(min_value=0, max_value=30), min_size=40, max_size=40),
        min_size=1,
        max_size=4,
    ),
    priced=st.lists(st.booleans(), min_size=160, max_size=160),
)
def test_flags_never_change_sales_and_are_aligned(
    data: list[list[int]], priced: list[bool]
) -> None:
    """Property: for random series, sales are untouched and flags are aligned booleans."""
    n_days = 40
    panel = pd.DataFrame(
        {
            "id": np.repeat([f"s{index}" for index in range(len(data))], n_days),
            "date": np.tile(pd.date_range("2012-01-01", periods=n_days).to_numpy(), len(data)),
            "sales": np.array(data, dtype=np.int16).reshape(-1),
        }
    )
    prices = np.where(np.array(priced[: len(panel)]), 1.5, np.nan).astype(np.float32)
    panel["sell_price"] = prices
    config = PipelineConfig(profile_end_day=30, rate_window_days=14)
    out = add_availability_flags(panel, config)
    assert out["sales"].equals(panel["sales"])
    assert len(out) == len(panel)
    for name in FLAG_COLUMNS:
        assert out[name].dtype == bool
    sales = out["sales"].to_numpy()
    assert not (out["is_probable_stockout"].to_numpy() & (sales > 0)).any()
    assert not (out["is_prelaunch"].to_numpy() & out["is_probable_stockout"].to_numpy()).any()
