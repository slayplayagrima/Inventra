"""Compact daily-sales storage: decode(encode(panel)) is the panel, for every kind of file."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from inventra.db.sparse import DENSE_COLUMNS, SparseEncodingError, decode, encode
from inventra.ingest import ImportLimits, import_sales

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "ingest" / "fixtures"
RETAIL = ROOT / "tests" / "fixtures" / "online_retail_ii" / "lines.csv"
RETAIL_MAPPING = {
    "item_id": "StockCode",
    "units": "Quantity",
    "timestamp": "InvoiceDate",
    "sell_price": "Price",
    "bill_id": "Invoice",
}
PANELS = sorted((ROOT / "data" / "processed").glob("m5_panel_*.parquet"))


def dense(panel: pd.DataFrame) -> pd.DataFrame:
    """An imported or prepared panel in the layout `encode` takes."""
    n = len(panel)
    return pd.DataFrame(
        {
            "series_id": panel["id"].astype(str).to_numpy(),
            "store_id": panel["store_id"].astype(str).to_numpy(),
            "day": pd.to_datetime(panel["date"]).dt.date.to_numpy(),
            "d_num": panel["d_num"].astype(int).to_numpy(),
            "units": panel["sales"].astype("float64").to_numpy(),
            "returns_units": (
                panel["returns_units"].astype("float64").to_numpy()
                if "returns_units" in panel
                else np.full(n, np.nan)
            ),
            "day_status": (
                panel["day_status"].astype(str).to_numpy()
                if "day_status" in panel
                else np.full(n, "observed", dtype=object)
            ),
            "sell_price": (
                panel["sell_price"].astype("float64").to_numpy()
                if "sell_price" in panel
                else np.full(n, np.nan)
            ),
            "snap": panel["snap"].astype(int).to_numpy() if "snap" in panel else np.zeros(n, int),
            "event_name": (
                [None if pd.isna(e) else str(e) for e in panel["event_name_1"]]
                if "event_name_1" in panel
                else [None] * n
            ),
        }
    )


def round_trip(frame: pd.DataFrame) -> pd.DataFrame:
    compact = encode(frame)
    return decode(
        sales=compact.sales,
        prices=compact.prices,
        calendar=compact.calendar,
        first_days=compact.first_days,
        stores=compact.stores,
        implicit_zero_status=compact.implicit_zero_status,
        first_day=compact.first_day,
        last_day=compact.last_day,
        first_d_num=compact.first_d_num,
    )


def assert_same(expected: pd.DataFrame, actual: pd.DataFrame) -> None:
    want = expected.sort_values(["series_id", "day"], kind="stable").reset_index(drop=True)
    assert list(actual.columns) == list(DENSE_COLUMNS)
    assert len(actual) == len(want)
    assert (actual["series_id"].to_numpy() == want["series_id"].to_numpy()).all()
    assert (actual["store_id"].to_numpy() == want["store_id"].to_numpy()).all()
    assert (actual["day"].to_numpy() == want["day"].to_numpy()).all()
    assert (actual["d_num"].to_numpy() == want["d_num"].to_numpy()).all()
    assert (actual["day_status"].to_numpy() == want["day_status"].to_numpy()).all()
    assert (actual["snap"].to_numpy() == want["snap"].to_numpy()).all()
    events = [None if pd.isna(e) else e for e in want["event_name"]]
    assert list(actual["event_name"]) == events
    for name in ("units", "returns_units", "sell_price"):
        np.testing.assert_array_equal(actual[name].to_numpy(), want[name].to_numpy())


def _daily_with_gaps(policy: str) -> pd.DataFrame:
    lines = (FIXTURES / "daily_2stores_20days.csv").read_text().splitlines()
    kept = [
        line
        for line in lines
        if not (",S1," in line and line.startswith(("2024-01-11", "2024-01-12")))  # store gap
        and not line.startswith("2024-01-05,S1,A,")  # item gap
        and not (",S2,C," in line and line[8:10] in ("01", "02", "03"))  # pre-launch
        and not (",S1,B," in line and line[8:10] in ("19", "20"))  # trailing gap
    ]
    result = import_sales("\n".join(kept).encode(), missing_day_policy=policy)  # type: ignore[arg-type]
    return dense(result.panel)


CASES = {
    "daily gaps, zero policy": lambda: _daily_with_gaps("zero"),
    "daily gaps, missing policy": lambda: _daily_with_gaps("missing"),
    "bill lines with returns": lambda: dense(
        import_sales(
            (FIXTURES / "lines_returns.csv").read_bytes(),
            missing_day_policy="zero",
            format="lines",
            timezone="Asia/Kolkata",
        ).panel
    ),
    "weighed items": lambda: dense(
        import_sales(
            (FIXTURES / "lines_kg.csv").read_bytes(), missing_day_policy="zero", format="lines"
        ).panel
    ),
    "real bill lines (Online Retail II)": lambda: dense(
        import_sales(
            RETAIL.read_bytes(),
            missing_day_policy="zero",
            column_mapping=RETAIL_MAPPING,
            format="lines",
            timezone="Europe/London",
            limits=ImportLimits(closure_day_allowance=19),
        ).panel
    ),
}


@pytest.mark.parametrize("case", list(CASES))
def test_decode_returns_the_panel_exactly(case: str) -> None:
    frame = CASES[case]()
    assert_same(frame, round_trip(frame))


def test_tiny_m5_round_trips(tiny_panel: pd.DataFrame) -> None:
    frame = dense(tiny_panel)
    assert_same(frame, round_trip(frame))
    compact = encode(frame)
    assert compact.counts["sales_rows"] < len(frame)
    assert compact.counts["calendar_rows"] == frame["store_id"].nunique() * frame["day"].nunique()


def test_the_implied_zero_status_follows_the_file() -> None:
    assert encode(_daily_with_gaps("missing")).implicit_zero_status == "observed"
    retail = CASES["real bill lines (Online Retail II)"]()
    compact = encode(retail)
    assert compact.implicit_zero_status == "zero_filled"
    # every stored row says something: a sale, a missing day, a return or another status
    stored = compact.sales
    assert not (
        (stored["units"] == 0)
        & stored["returns_units"].isna()
        & (stored["day_status"] == "zero_filled")
    ).any()
    assert compact.counts["sales_rows"] < compact.counts["dense_rows"]


def test_missing_and_pre_launch_days_survive() -> None:
    frame = _daily_with_gaps("missing")
    back = round_trip(frame)
    statuses = set(back["day_status"])
    assert {"prelaunch", "store_gap", "item_gap", "trailing_gap", "observed"} <= statuses
    assert back.loc[back["day_status"] != "observed", "units"].isna().all()


def test_a_cutoff_returns_the_leading_days() -> None:
    frame = _daily_with_gaps("zero")
    compact = encode(frame)
    cutoff = compact.first_day + pd.Timedelta(days=9)
    part = decode(
        sales=compact.sales,
        prices=compact.prices,
        calendar=compact.calendar,
        first_days=compact.first_days,
        stores=compact.stores,
        implicit_zero_status=compact.implicit_zero_status,
        first_day=compact.first_day,
        last_day=compact.last_day,
        first_d_num=compact.first_d_num,
        cutoff=cutoff,
    )
    assert_same(frame[pd.to_datetime(frame["day"]) <= pd.Timestamp(cutoff)], part)


def test_panels_with_holes_or_conflicts_are_refused() -> None:
    frame = _daily_with_gaps("zero")
    with pytest.raises(SparseEncodingError, match="every day"):
        encode(frame.drop(index=frame.index[3]))
    shifted = frame.copy()
    shifted.loc[shifted.index[3], "d_num"] += 5
    with pytest.raises(SparseEncodingError, match="d_num"):
        encode(shifted)
    conflict = frame.copy()
    first_s1 = conflict.index[conflict["store_id"] == "S1"][0]
    conflict.loc[first_s1, "snap"] = 1
    with pytest.raises(SparseEncodingError, match="SNAP or event"):
        encode(conflict)


@pytest.mark.skipif(not PANELS, reason="the M5 sample is not prepared locally")
def test_the_m5_sample_round_trips_and_shrinks() -> None:
    frame = dense(pd.read_parquet(PANELS[-1]))
    compact = encode(frame)
    assert_same(frame, round_trip(frame))
    stored = sum(compact.counts[k] for k in ("sales_rows", "price_rows", "calendar_rows"))
    assert stored < 0.6 * len(frame)
