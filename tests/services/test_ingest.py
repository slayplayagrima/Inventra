"""Tests for client sales and stock imports: every gap class under both policies, and limits."""

from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import pytest

from inventra.services.ingest import (
    ImportLimits,
    ImportRejectedError,
    import_sales,
    import_stock,
)

START = pd.Timestamp("2024-01-01")
DAYS = 100


def sales_rows(
    stores: tuple[str, ...] = ("S1", "S2"), items: tuple[str, ...] = ("A", "B", "C")
) -> pd.DataFrame:
    """Complete daily rows for every store x item pair, with deterministic units."""
    rng = np.random.default_rng(0)
    rows = [
        {
            "date": (START + pd.Timedelta(days=d)).strftime("%Y-%m-%d"),
            "store_id": store,
            "item_id": item,
            "units": int(rng.poisson(3)),
            "sell_price": 2.5,
        }
        for store in stores
        for item in items
        for d in range(DAYS)
    ]
    return pd.DataFrame(rows)


def drop(frame: pd.DataFrame, store: str | None, item: str | None, days: range) -> pd.DataFrame:
    dates = {(START + pd.Timedelta(days=d)).strftime("%Y-%m-%d") for d in days}
    mask = frame["date"].isin(dates)
    if store is not None:
        mask &= frame["store_id"] == store
    if item is not None:
        mask &= frame["item_id"] == item
    return frame[~mask]


def csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode()


def statuses(result: Any, series: str) -> pd.Series:
    panel = result.panel
    return panel.loc[panel["id"].str.endswith(f":{series}"), "day_status"].reset_index(drop=True)


def sales(result: Any, series: str) -> np.ndarray:
    panel = result.panel
    return panel.loc[panel["id"].str.endswith(f":{series}"), "sales"].to_numpy()


def test_policy_is_required() -> None:
    with pytest.raises(ImportRejectedError, match="missing_day_policy"):
        import_sales(csv(sales_rows()), missing_day_policy="maybe")  # type: ignore[arg-type]


def test_complete_data_is_all_observed_and_dense() -> None:
    result = import_sales(csv(sales_rows()), missing_day_policy="missing")
    assert len(result.panel) == 6 * DAYS
    assert set(result.panel["day_status"]) == {"observed"}
    assert result.gap_report["missing_share"] == 0
    assert result.panel.groupby("id")["d_num"].apply(list).map(len).eq(DAYS).all()


@pytest.mark.parametrize(
    ("policy", "status", "expected"), [("zero", "zero_filled", 0.0), ("missing", "item_gap", None)]
)
def test_item_gaps_follow_the_policy(policy: str, status: str, expected: float | None) -> None:
    frame = drop(sales_rows(), "S1", "A", range(40, 45))
    result = import_sales(csv(frame), missing_day_policy=policy)  # type: ignore[arg-type]
    gap = statuses(result, "S1:A").iloc[40:45]
    values = sales(result, "S1:A")[40:45]
    assert set(gap) == {status}
    if expected is None:
        assert np.isnan(values).all()
    else:
        assert (values == expected).all()


@pytest.mark.parametrize(
    ("policy", "status"), [("zero", "zero_filled"), ("missing", "trailing_gap")]
)
def test_trailing_gaps_follow_the_policy(policy: str, status: str) -> None:
    frame = drop(sales_rows(), "S1", "B", range(95, DAYS))
    result = import_sales(csv(frame), missing_day_policy=policy)  # type: ignore[arg-type]
    assert set(statuses(result, "S1:B").iloc[95:]) == {status}


@pytest.mark.parametrize("policy", ["zero", "missing"])
def test_prelaunch_days_are_missing_and_not_counted_as_gaps(policy: str) -> None:
    frame = drop(sales_rows(), "S2", "C", range(30))
    result = import_sales(csv(frame), missing_day_policy=policy)  # type: ignore[arg-type]
    assert set(statuses(result, "S2:C").iloc[:30]) == {"prelaunch"}
    assert np.isnan(sales(result, "S2:C")[:30]).all()
    assert result.gap_report["missing_share"] == 0


@pytest.mark.parametrize("policy", ["zero", "missing"])
def test_store_gaps_are_always_missing(policy: str) -> None:
    frame = drop(sales_rows(), "S1", None, range(50, 53))
    result = import_sales(csv(frame), missing_day_policy=policy)  # type: ignore[arg-type]
    for item in ("A", "B", "C"):
        assert set(statuses(result, f"S1:{item}").iloc[50:53]) == {"store_gap"}
        assert np.isnan(sales(result, f"S1:{item}")[50:53]).all()
    assert result.gap_report["stores"]["S1"]["store_gap_days"] == 3
    assert set(statuses(result, "S2:A")) == {"observed"}


def test_store_gaps_beyond_the_allowance_reject_the_import() -> None:
    frame = drop(sales_rows(), "S1", None, range(50, 58))
    with pytest.raises(ImportRejectedError, match="closure allowance") as info:
        import_sales(csv(frame), missing_day_policy="zero")
    assert info.value.details["stores"] == {"S1": 8}
    relaxed = ImportLimits(closure_day_allowance=8)
    assert import_sales(csv(frame), missing_day_policy="zero", limits=relaxed).panel is not None


def test_a_store_that_stops_reporting_is_a_store_gap_not_zero_sales() -> None:
    frame = drop(sales_rows(), "S2", None, range(96, DAYS))
    result = import_sales(csv(frame), missing_day_policy="zero")
    assert set(statuses(result, "S2:A").iloc[96:]) == {"store_gap"}


def test_never_seen_pairs_are_not_created() -> None:
    frame = sales_rows()
    frame = frame[~((frame["store_id"] == "S2") & (frame["item_id"] == "C"))]
    result = import_sales(csv(frame), missing_day_policy="missing")
    assert result.panel["id"].nunique() == 5
    assert result.gap_report["no_history"]["count"] == 1


def test_a_sparse_series_is_excluded_and_listed() -> None:
    frame = drop(sales_rows(), "S1", "A", range(10, 40))
    result = import_sales(csv(frame), missing_day_policy="missing")
    assert not result.panel["id"].str.endswith(":S1:A").any()
    report = result.gap_report["too_sparse"]
    assert report["count"] == 1 and report["series"][0]["series"] == "S1:A"
    assert result.gap_report["n_series_kept"] == 5


def test_too_much_missing_data_overall_rejects_the_import() -> None:
    frame = sales_rows()
    for offset, item in enumerate(("A", "B", "C")):
        frame = drop(frame, None, item, range(10 + offset, DAYS - 1, 4))
    with pytest.raises(ImportRejectedError, match="post-launch days are missing"):
        import_sales(csv(frame), missing_day_policy="missing")


def test_the_densified_panel_is_capped() -> None:
    with pytest.raises(ImportRejectedError, match="densified panel would have 600 rows"):
        import_sales(
            csv(sales_rows()), missing_day_policy="zero", limits=ImportLimits(max_panel_rows=599)
        )


def test_the_row_count_is_capped() -> None:
    with pytest.raises(ImportRejectedError, match="more than 10 rows"):
        import_sales(
            csv(sales_rows()), missing_day_policy="zero", limits=ImportLimits(max_import_rows=10)
        )


def test_the_hash_covers_content_mapping_policy_and_thresholds() -> None:
    frame = sales_rows()
    base = import_sales(csv(frame), missing_day_policy="zero").dataset_id
    shuffled = frame.sample(frac=1.0, random_state=1)
    assert import_sales(csv(shuffled), missing_day_policy="zero").dataset_id == base
    assert import_sales(csv(frame), missing_day_policy="missing").dataset_id != base
    relaxed = ImportLimits(max_missing_share=0.3)
    assert import_sales(csv(frame), missing_day_policy="zero", limits=relaxed).dataset_id != base
    renamed = frame.rename(columns={"units": "qty"})
    mapped = import_sales(csv(renamed), missing_day_policy="zero", column_mapping={"units": "qty"})
    assert mapped.dataset_id != base
    assert (
        mapped.content_sha256 == import_sales(csv(frame), missing_day_policy="zero").content_sha256
    )
    changed = frame.copy()
    changed.loc[0, "units"] = int(changed.loc[0, "units"]) + 1
    assert import_sales(csv(changed), missing_day_policy="zero").dataset_id != base


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("units", "-1", "units must be a whole number"),
        ("units", "1.5", "units must be a whole number"),
        ("units", "", "units must be a whole number"),
        ("date", "01/02/2024", "YYYY-MM-DD"),
        ("store_id", "", "store_id must be"),
        ("item_id", "a:b", "item_id must be"),
    ],
)
def test_bad_values_are_rejected_with_row_numbers(column: str, value: str, message: str) -> None:
    frame = sales_rows().astype(str)
    frame.loc[3, column] = value
    with pytest.raises(ImportRejectedError, match=message) as info:
        import_sales(csv(frame), missing_day_policy="zero")
    assert info.value.details["rows"] == [4]


def test_duplicates_and_missing_columns_are_rejected() -> None:
    frame = sales_rows()
    with pytest.raises(ImportRejectedError, match="duplicate"):
        import_sales(csv(pd.concat([frame, frame.head(1)])), missing_day_policy="zero")
    with pytest.raises(ImportRejectedError, match="columns not found"):
        import_sales(csv(frame.drop(columns=["units"])), missing_day_policy="zero")


def test_stock_import_maps_pairs_and_refuses_unknown_ones() -> None:
    lookup = {("S1", "A"): "x:S1:A", ("S1", "B"): "x:S1:B"}
    good = b"store_id,item_id,on_hand\nS1,A,4\nS1,B,0\n"
    result = import_stock(good, lookup, date(2024, 4, 9))
    assert [r["series_id"] for r in result.rows] == ["x:S1:A", "x:S1:B"]
    assert result.rows[0]["on_order"] == 0.0 and result.rows[0]["as_of_day"] == date(2024, 4, 9)
    with pytest.raises(ImportRejectedError, match="not series of this dataset"):
        import_stock(b"store_id,item_id,on_hand\nS9,A,1\n", lookup, date(2024, 4, 9))
    with pytest.raises(ImportRejectedError, match="on_hand must be a number"):
        import_stock(b"store_id,item_id,on_hand\nS1,A,-2\n", lookup, date(2024, 4, 9))


def test_optional_columns_are_used_under_their_canonical_names() -> None:
    priced = import_sales(csv(sales_rows()), missing_day_policy="zero")
    assert priced.gap_report["has_prices"] is True
    assert priced.panel["sell_price"].notna().all()
    unpriced = import_sales(
        csv(sales_rows().drop(columns=["sell_price"])), missing_day_policy="zero"
    )
    assert unpriced.gap_report["has_prices"] is False
