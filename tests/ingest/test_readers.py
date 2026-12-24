"""Reading uploads: encodings, delimiters, Excel sheets and cells, and refused files."""

from pathlib import Path

import pytest
from openpyxl.xml import DEFUSEDXML

from inventra.ingest import ImportRejectedError, import_sales
from inventra.ingest.readers import read_table

FIXTURES = Path(__file__).parent / "fixtures"


def fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def test_utf8_bom_and_tab_delimiter_are_detected() -> None:
    table = read_table(fixture("daily_bom_tab.csv"))
    assert table.header == ["date", "store_id", "item_id", "units"]
    assert table.info == {"file_type": "csv", "encoding": "utf-8-sig", "delimiter": "tab"}
    assert table.frame["units"].tolist() == ["5", "0"]


def test_windows_1252_and_semicolons_are_read() -> None:
    table = read_table(fixture("daily_semicolon_cp1252.csv"))
    assert table.info["encoding"] == "cp1252" and table.info["delimiter"] == "semicolon"
    assert table.frame["dept_id"].tolist() == ["Café & Thé", "Café & Thé"]
    result = import_sales(fixture("daily_semicolon_cp1252.csv"), missing_day_policy="zero")
    assert result.panel["sales"].tolist() == [3.0, 1.0]
    assert result.gap_report["file"]["encoding"] == "cp1252"


def test_xlsx_reads_the_named_sheet_with_date_cells_and_skips_blank_rows() -> None:
    raw = fixture("daily.xlsx")
    table = read_table(raw, sheet="Sales")
    assert table.info["file_type"] == "xlsx" and table.info["sheets"] == ["Notes", "Sales"]
    assert table.header == ["date", "store_id", "item_id", "units", "sell_price"]
    assert len(table.frame) == 6
    assert table.frame.iloc[0].tolist() == ["2024-03-01", "S1", "BISCUIT", "6", "10"]
    assert table.frame.iloc[2]["sell_price"] == "9.5"
    result = import_sales(raw, missing_day_policy="zero", sheet="Sales")
    assert result.gap_report["n_series_kept"] == 2
    assert result.panel["sales"].tolist() == [6.0, 0.0, 4.0, 2.0, 3.0, 1.0]


def test_xlsx_sheet_errors_are_explained() -> None:
    with pytest.raises(ImportRejectedError, match="columns not found"):
        import_sales(fixture("daily.xlsx"), missing_day_policy="zero")  # first sheet: notes
    with pytest.raises(ImportRejectedError, match="sheet not found") as info:
        import_sales(fixture("daily.xlsx"), missing_day_policy="zero", sheet="Stock")
    assert info.value.details["sheets"] == ["Notes", "Sales"]
    with pytest.raises(ImportRejectedError, match=r"sheet applies to \.xlsx"):
        import_sales(fixture("daily_ddmm.csv"), missing_day_policy="zero", sheet="Sales")


def test_unsafe_or_unsupported_files_are_refused() -> None:
    assert DEFUSEDXML is True
    with pytest.raises(ImportRejectedError, match="workbook expands to"):
        import_sales(
            fixture("daily.xlsx"),
            missing_day_policy="zero",
            sheet="Sales",
            max_uncompressed_bytes=1_000,
        )
    with pytest.raises(ImportRejectedError, match=r"\.xls\) files are not supported"):
        import_sales(fixture("legacy.xls"), missing_day_policy="zero")
    with pytest.raises(ImportRejectedError, match="file is empty"):
        import_sales(b"  \n", missing_day_policy="zero")
