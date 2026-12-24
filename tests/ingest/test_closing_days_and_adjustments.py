"""Weekly closing days, stock adjustments and header aliases, on real and hand-written files."""

from pathlib import Path

import pandas as pd
import pytest

from inventra.ingest import ImportRejectedError, import_sales, preview_sales
from inventra.ingest.mapping import suggest
from inventra.ingest.sales import closed_weekdays_parse

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).parent / "fixtures"
RETAIL = ROOT / "tests" / "fixtures" / "online_retail_ii" / "lines.csv"
RETAIL_ARGS = {
    "missing_day_policy": "zero",
    "format": "lines",
    "timezone": "Europe/London",
    # the import never guesses a mapping; this is the preview's suggestion, sent back
    "column_mapping": {
        "item_id": "StockCode",
        "units": "Quantity",
        "timestamp": "InvoiceDate",
        "sell_price": "Price",
        "bill_id": "Invoice",
    },
}


def _status(result: object, series: str) -> pd.Series:
    panel = result.panel  # type: ignore[attr-defined]
    rows = panel[panel["id"].str.endswith(f":{series}")]
    return rows.set_index(rows["date"].dt.strftime("%Y-%m-%d"))["day_status"]


def test_export_headers_map_without_a_column_mapping() -> None:
    header = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price"]
    fields = ("item_id", "units", "timestamp", "sell_price", "bill_id")
    assert suggest(header, fields) == {
        "item_id": "StockCode",
        "units": "Quantity",
        "timestamp": "InvoiceDate",
        "sell_price": "Price",
        "bill_id": "Invoice",
    }
    for name in ("stock_code", "InvoiceNo", "invoice_no", "bill_no"):
        assert suggest([name], ("item_id", "bill_id")) != {}


def test_the_preview_suggests_saturday_and_the_cancellation_prefix() -> None:
    preview = preview_sales(RETAIL.read_bytes(), format="lines", timezone="Europe/London")
    assert preview["errors"] == []
    suggested = dict(preview["suggested_mapping"])
    assert suggested.pop("store_id") == "store_id"
    assert suggested == RETAIL_ARGS["column_mapping"]
    assert preview["suggested_closed_weekdays"] == ["SAT"]
    assert preview["closed_weekdays_by_store"] == {"UK_ONLINE": ["SAT"]}
    assert preview["suggested_return_bill_prefix"] == "C"


def test_a_shop_closed_on_saturdays_imports_under_the_default_allowance() -> None:
    raw = RETAIL.read_bytes()
    with pytest.raises(ImportRejectedError, match="closure allowance") as info:
        import_sales(raw, **RETAIL_ARGS)  # type: ignore[arg-type]
    assert info.value.details["stores"] == {"UK_ONLINE": 19}
    result = import_sales(raw, closed_weekdays="SAT", **RETAIL_ARGS)  # type: ignore[arg-type]
    report = result.gap_report
    assert report["closed_weekdays"] == ["SAT"]
    assert report["stores"]["UK_ONLINE"] == {
        "store_gap_days": 2,
        "dates": ["2011-05-30", "2011-08-29"],  # the two UK bank holidays
        "closed_days": 17,
    }
    assert report["day_status_counts"]["closed"] == 6 * 17
    closed = result.panel[result.panel["day_status"] == "closed"]
    assert set(closed["date"].dt.day_name()) == {"Saturday"}
    assert closed["sales"].isna().all()
    # closed days are neither gaps nor post-launch days, so the missing share ignores them
    assert report["missing_share"] == pytest.approx(12 / (6 * 120 - 2 - 6 * 17), abs=1e-6)


def test_a_sale_on_a_declared_closing_day_is_an_ordinary_day() -> None:
    raw = (FIXTURES / "lines_closed_sundays.csv").read_bytes()
    result = import_sales(raw, missing_day_policy="zero", format="lines", closed_weekdays="SUN")
    s2 = _status(result, "S2:A")
    assert s2["2024-03-17"] == "observed"
    assert {s2[d] for d in ("2024-03-10", "2024-03-24", "2024-03-31")} == {"closed"}
    assert set(_status(result, "S1:A")) == {"observed"}  # S1 is open every Sunday
    preview = preview_sales(raw, format="lines")
    assert preview["closed_weekdays_by_store"] == {"S1": [], "S2": []}  # S2: 3 of 4 Sundays


def test_closing_days_change_the_dataset_id_only_when_given() -> None:
    raw = (FIXTURES / "lines_closed_sundays.csv").read_bytes()
    base = import_sales(raw, missing_day_policy="zero", format="lines")
    blank = import_sales(raw, missing_day_policy="zero", format="lines", closed_weekdays=" ")
    sunday = import_sales(raw, missing_day_policy="zero", format="lines", closed_weekdays="SUN")
    assert blank.dataset_id == base.dataset_id
    assert sunday.dataset_id != base.dataset_id
    assert "closed" not in base.gap_report["day_status_counts"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [("SAT", (5,)), ("sat, Sunday", (5, 6)), ("MON;fri", (0, 4)), ("", ()), (None, ())],
)
def test_closed_weekdays_are_read_from_short_or_full_names(
    value: str | None, expected: tuple[int, ...]
) -> None:
    assert closed_weekdays_parse(value) == expected


@pytest.mark.parametrize("value", ["SATT", "weekend", "MON,TUE,WED,THU,FRI,SAT,SUN"])
def test_unclear_closed_weekdays_are_refused(value: str) -> None:
    with pytest.raises(ImportRejectedError, match="closed_weekdays"):
        closed_weekdays_parse(value)


def test_negative_lines_off_return_bills_are_stock_adjustments() -> None:
    raw = (FIXTURES / "lines_adjustments.csv").read_bytes()
    plain = import_sales(raw, missing_day_policy="zero", format="lines")
    assert plain.gap_report["lines"]["n_return_lines"] == 3
    assert plain.gap_report["returns"]["units_returned"] == 6.0
    result = import_sales(raw, missing_day_policy="zero", format="lines", return_bill_prefix="C")
    lines = result.gap_report["lines"]
    assert lines["n_return_lines"] == 1  # C2
    assert lines["n_adjustment_lines"] == 2  # B3's negative line and ADJ4
    assert lines["adjustment_units"] == 5.0
    assert result.gap_report["returns"]["units_returned"] == 1.0
    panel = result.panel
    b = panel[panel["id"].str.endswith(":S1:B")]
    on_second = b[b["date"] == pd.Timestamp("2024-03-02")]
    # only adjustments on 03-02, so B has no sale row that day
    assert list(on_second["day_status"]) == ["zero_filled"]
    assert result.dataset_id != plain.dataset_id


def test_mixed_prefixes_on_negative_bills_get_no_suggestion() -> None:
    raw = (FIXTURES / "lines_adjustments.csv").read_bytes()
    assert preview_sales(raw, format="lines")["suggested_return_bill_prefix"] is None


def test_the_return_prefix_needs_bill_lines_with_bill_ids() -> None:
    daily = b"date,store_id,item_id,units\n2024-03-01,S1,A,1\n"
    with pytest.raises(ImportRejectedError, match="format='lines'"):
        import_sales(daily, missing_day_policy="zero", return_bill_prefix="C")
    with pytest.raises(ImportRejectedError, match="needs a bill_id"):
        import_sales(daily, missing_day_policy="zero", format="lines", return_bill_prefix="C")
