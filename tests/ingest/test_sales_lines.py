"""Bill-line imports and the new daily options: returns, units, dates and timezones."""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from inventra.ingest import ImportLimits, ImportRejectedError, import_sales

FIXTURES = Path(__file__).parent / "fixtures"
# Dataset ids of daily_parity.csv computed with the first import version (main at 34deff1).
PARITY_IDS = {
    "zero": "0754b42986ca3c5d8009fe101649ab79f53462243ec8a0e0d53c0ed9872cf7f2",
    "missing": "cb51c0b02b2d1cc939e98766be64adb550a7c0b90bd32d1c45108e6e649ac4ff",
}


def fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def daily(result: Any, column: str = "sales") -> dict[tuple[str, str], list[Any]]:
    """Per item: (date, value) pairs of the panel."""
    panel = result.panel
    out: dict[tuple[str, str], list[Any]] = {}
    for (store, item), group in panel.groupby(["store_id", "item_id"], sort=True):
        values = group[column].tolist()
        dates = group["date"].dt.strftime("%Y-%m-%d").tolist()
        out[(str(store), str(item))] = list(zip(dates, values, strict=True))
    return out


@pytest.mark.parametrize("policy", ["zero", "missing"])
def test_whole_unit_daily_files_keep_their_version_1_dataset_ids(policy: str) -> None:
    result = import_sales(fixture("daily_parity.csv"), missing_day_policy=policy)  # type: ignore[arg-type]
    assert result.dataset_id == PARITY_IDS[policy]
    assert "returns_units" not in result.panel
    assert set(result.panel["unit"]) == {"piece"}


def test_bill_lines_sum_to_gross_daily_units_with_returns_kept_apart() -> None:
    result = import_sales(
        fixture("lines_returns.csv"),
        missing_day_policy="zero",
        format="lines",
        timezone="Asia/Kolkata",
    )
    assert daily(result) == {
        ("S1", "RICE5"): [("2024-03-01", 2.0), ("2024-03-02", 0.0), ("2024-03-03", 1.0)],
        ("S1", "SOAP"): [("2024-03-01", 4.0), ("2024-03-02", 2.0), ("2024-03-03", 4.0)],
    }
    assert daily(result, "returns_units") == {
        ("S1", "RICE5"): [("2024-03-01", 0.0), ("2024-03-02", 1.0), ("2024-03-03", 0.0)],
        ("S1", "SOAP"): [("2024-03-01", 0.0), ("2024-03-02", 1.0), ("2024-03-03", 0.0)],
    }
    prices = daily(result, "sell_price")
    assert prices[("S1", "SOAP")][0] == ("2024-03-01", 41.875)  # (3 x 42.50 + 1 x 40.00) / 4
    assert pd.isna(prices[("S1", "RICE5")][1][1])  # a returns-only day has no sale price
    report = result.gap_report
    assert report["format"] == "lines" and report["rows_in_file"] == 8
    assert report["lines"] == {"n_lines": 8, "n_return_lines": 2, "n_bills": 6}
    assert report["returns"]["units_returned"] == 2.0
    assert report["day_status_counts"]["observed"] == 6


def test_returns_change_the_dataset_id_but_never_the_demand() -> None:
    lines = fixture("lines_returns.csv").decode()
    without_returns = "\n".join(
        line for line in lines.splitlines() if not (",-1," in line or line.endswith(",return"))
    ).encode()
    a = import_sales(lines.encode(), missing_day_policy="zero", format="lines", timezone="UTC")
    b = import_sales(without_returns, missing_day_policy="zero", format="lines", timezone="UTC")
    assert a.dataset_id != b.dataset_id
    assert a.panel["sales"].tolist() == b.panel["sales"].tolist()


def test_line_order_does_not_change_the_dataset() -> None:
    lines = fixture("lines_returns.csv").decode().splitlines()
    reordered = "\n".join([lines[0], *reversed(lines[1:])]).encode()
    options: dict[str, Any] = {"missing_day_policy": "zero", "format": "lines"}
    a = import_sales(fixture("lines_returns.csv"), timezone="Asia/Kolkata", **options)
    b = import_sales(reordered, timezone="Asia/Kolkata", **options)
    assert a.dataset_id == b.dataset_id


def test_weighed_items_keep_decimals_and_grams_become_kilograms() -> None:
    result = import_sales(fixture("lines_kg.csv"), missing_day_policy="zero", format="lines")
    assert daily(result) == {
        ("S1", "EGG12"): [("2024-03-01", 2.0), ("2024-03-02", 1.0)],
        ("S1", "MILK"): [("2024-03-01", 1.5), ("2024-03-02", 2.0)],
        ("S1", "ONION"): [("2024-03-01", 1.75), ("2024-03-02", 0.75)],
    }
    units = result.panel.drop_duplicates("item_id").set_index("item_id")["unit"].astype(str)
    assert units.to_dict() == {"EGG12": "piece", "MILK": "l", "ONION": "kg"}
    assert result.gap_report["items_by_unit"] == {"kg": 1, "l": 1, "piece": 1}


def test_unit_rules_are_enforced() -> None:
    with pytest.raises(ImportRejectedError, match="units must be a whole number") as info:
        import_sales(
            fixture("lines_fractional_pieces.csv"), missing_day_policy="zero", format="lines"
        )
    assert info.value.details["rows"] == [2]
    with pytest.raises(ImportRejectedError, match="more than one unit"):
        import_sales(fixture("lines_mixed_units.csv"), missing_day_policy="zero", format="lines")


def test_naive_timestamps_need_a_timezone_and_are_store_time() -> None:
    with pytest.raises(ImportRejectedError, match="without a UTC offset need timezone"):
        import_sales(fixture("lines_returns.csv"), missing_day_policy="zero", format="lines")
    # The wall-clock date is the store day whatever the timezone.
    for tz in ("Asia/Kolkata", "America/New_York"):
        result = import_sales(
            fixture("lines_returns.csv"), missing_day_policy="zero", format="lines", timezone=tz
        )
        assert result.gap_report["first_day"] == "2024-03-01"
        assert result.gap_report["day_assignment"]["timezone"] == tz


def test_utc_timestamps_are_converted_to_the_store_day() -> None:
    with pytest.raises(ImportRejectedError, match="UTC timestamps need timezone"):
        import_sales(fixture("lines_utc.csv"), missing_day_policy="zero", format="lines")
    result = import_sales(
        fixture("lines_utc.csv"), missing_day_policy="zero", format="lines", timezone="Asia/Kolkata"
    )
    # 18:29:59Z is 23:59:59 in India (1 March); 18:30:00Z is midnight (2 March).
    assert daily(result) == {("S1", "TEA"): [("2024-03-01", 2.0), ("2024-03-02", 3.0)]}


def test_offset_timestamps_use_their_offset_unless_a_timezone_is_given() -> None:
    as_written = import_sales(
        fixture("lines_offset.csv"), missing_day_policy="zero", format="lines"
    )
    assert daily(as_written) == {("S1", "TEA"): [("2024-03-01", 1.0), ("2024-03-02", 2.0)]}
    london = import_sales(
        fixture("lines_offset.csv"),
        missing_day_policy="zero",
        format="lines",
        timezone="Europe/London",
    )
    assert daily(london) == {("S1", "TEA"): [("2024-03-01", 3.0)]}


def test_day_first_dates_need_date_format() -> None:
    with pytest.raises(ImportRejectedError, match="ambiguous, so pass date_format") as info:
        import_sales(fixture("daily_ddmm.csv"), missing_day_policy="zero")
    assert info.value.details["rows"] == [1, 2, 3]
    day_first = import_sales(
        fixture("daily_ddmm.csv"), missing_day_policy="zero", date_format="DD/MM/YYYY"
    )
    assert daily(day_first) == {
        ("S1", "DAL"): [("2025-04-03", 4.0), ("2025-04-04", 0.0), ("2025-04-05", 2.0)]
    }
    month_first = import_sales(
        fixture("daily_ddmm.csv"),
        missing_day_policy="zero",
        date_format="MM/DD/YYYY",
        limits=ImportLimits(closure_day_allowance=100, max_missing_share=1.0),
    )
    assert month_first.gap_report["first_day"] == "2025-03-04"
    assert month_first.gap_report["last_day"] == "2025-05-04"


def test_bad_options_are_refused() -> None:
    raw = fixture("lines_utc.csv")
    with pytest.raises(ImportRejectedError, match="IANA"):
        import_sales(raw, missing_day_policy="zero", format="lines", timezone="../etc/passwd")
    with pytest.raises(ImportRejectedError, match="unsupported date_format"):
        import_sales(raw, missing_day_policy="zero", format="lines", date_format="YY-MM-DD")
    with pytest.raises(ImportRejectedError, match="format must be"):
        import_sales(raw, missing_day_policy="zero", format="weekly")  # type: ignore[arg-type]
