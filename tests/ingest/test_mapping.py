"""Column mapping and the import preview (which never stores anything)."""

from pathlib import Path

import pytest

from inventra.ingest import ImportRejectedError, preview_sales
from inventra.ingest.mapping import (
    LINES_DAY_FIELDS,
    LINES_OPTIONAL,
    LINES_REQUIRED,
    resolve,
    suggest,
)

FIXTURES = Path(__file__).parent / "fixtures"


def fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def test_suggestions_come_from_common_export_headers() -> None:
    header = ["Bill No", "Bill Date", "Branch", "Item Code", "Qty", "Rate", "UOM", "Txn Type"]
    assert suggest(header, (*LINES_REQUIRED, *LINES_DAY_FIELDS, *LINES_OPTIONAL)) == {
        "store_id": "Branch",
        "item_id": "Item Code",
        "units": "Qty",
        "date": "Bill Date",
        "sell_price": "Rate",
        "unit": "UOM",
        "is_return": "Txn Type",
        "bill_id": "Bill No",
    }


def test_resolve_uses_one_day_field_and_refuses_unknown_or_double_mappings() -> None:
    both = ["date", "timestamp", "store_id", "item_id", "units"]
    used = resolve(both, None, LINES_REQUIRED, LINES_OPTIONAL, LINES_DAY_FIELDS)
    assert "date" in used and "timestamp" not in used
    chosen = resolve(
        both, {"timestamp": "timestamp"}, LINES_REQUIRED, LINES_OPTIONAL, LINES_DAY_FIELDS
    )
    assert "timestamp" in chosen and "date" not in chosen
    with pytest.raises(ImportRejectedError, match="map only one"):
        resolve(
            both,
            {"date": "date", "timestamp": "timestamp"},
            LINES_REQUIRED,
            (),
            ("date", "timestamp"),
        )
    with pytest.raises(ImportRejectedError, match="needs one of the columns"):
        resolve(["store_id", "item_id", "units"], None, LINES_REQUIRED, (), LINES_DAY_FIELDS)
    with pytest.raises(ImportRejectedError, match="unknown fields"):
        resolve(both, {"quantity": "units"}, LINES_REQUIRED, (), LINES_DAY_FIELDS)


def test_preview_suggests_a_mapping_and_parses_the_first_rows() -> None:
    preview = preview_sales(fixture("export_headers.csv"), format="lines")
    assert preview["saved"] is False and preview["errors"] == []
    assert preview["mapping_used"] == preview["suggested_mapping"]
    assert preview["date_format_candidates"] == ["YYYY-MM-DD"]
    assert preview["lines"] == {"n_lines": 3, "n_return_lines": 1, "n_bills": 2}
    assert preview["sample"] == [
        {"date": "2024-03-01", "store_id": "MAIN", "item_id": "ATTA10", "units": 1.0,
         "returns_units": 0.0, "unit": "piece", "sell_price": 450.0},
        {"date": "2024-03-01", "store_id": "MAIN", "item_id": "SUGAR", "units": 2.5,
         "returns_units": 0.0, "unit": "kg", "sell_price": 48.0},
        {"date": "2024-03-02", "store_id": "MAIN", "item_id": "ATTA10", "units": 0.0,
         "returns_units": 1.0, "unit": "piece", "sell_price": 450.0},
    ]  # fmt: skip


def test_preview_reports_ambiguous_dates_instead_of_guessing() -> None:
    preview = preview_sales(fixture("daily_ddmm.csv"))
    assert preview["date_format_candidates"] == ["DD/MM/YYYY", "MM/DD/YYYY"]
    assert preview["sample"] == []
    assert "ambiguous" in preview["errors"][0]["message"]
    chosen = preview_sales(fixture("daily_ddmm.csv"), date_format="DD/MM/YYYY")
    assert chosen["errors"] == []
    assert [row["date"] for row in chosen["sample"]] == ["2025-04-03", "2025-04-04", "2025-04-05"]


def test_preview_collects_errors_without_raising() -> None:
    assert preview_sales(fixture("legacy.xls"))["errors"][0]["message"].startswith("Excel 97")
    bad_zone = preview_sales(fixture("lines_utc.csv"), format="lines", timezone="Mars/Base")
    assert "IANA" in bad_zone["errors"][0]["message"]
    no_zone = preview_sales(fixture("lines_utc.csv"), format="lines")
    assert "UTC timestamps need timezone" in no_zone["errors"][0]["message"]
