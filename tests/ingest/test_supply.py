"""Suppliers, supply terms, open orders and stock counts, on hand-written fixture files.

The supplier values are hand-written test values, not real supplier terms; the item codes and
the store are those of the Online Retail II extract.
"""

from datetime import date
from pathlib import Path

import pytest

from inventra.ingest import (
    ImportRejectedError,
    parse_open_orders,
    parse_stock_counts,
    parse_supplier_items,
    parse_suppliers,
)

FIXTURES = Path(__file__).parent / "fixtures" / "catalog"
UNITS = dict.fromkeys(("20725", "21212", "22386", "22993", "72760B", "82482"), "piece")
SUPPLIERS = {"SUP_A", "SUP_B"}
STORES = {"UK_ONLINE"}
SNAPSHOT_DAY = date(2011, 8, 30)


def _terms(body: bytes, preferred_now: dict[str, str] | None = None) -> object:
    return parse_supplier_items(
        body,
        item_units={**UNITS, "RICE": "kg"},
        suppliers=SUPPLIERS,
        preferred_now=preferred_now or {},
    )


def test_suppliers_read_with_their_default_terms() -> None:
    parsed = parse_suppliers((FIXTURES / "suppliers.csv").read_bytes())
    assert parsed.rows == [
        {
            "supplier_id": "SUP_A",
            "name": "Test supplier A",
            "currency": "GBP",
            "min_order_value": 150.0,
            "default_lead_time_days": 5,
            "order_weekdays": "MON,THU",
        },
        {
            "supplier_id": "SUP_B",
            "name": "Test supplier B",
            "currency": "GBP",
            "min_order_value": None,
            "default_lead_time_days": 10,
            "order_weekdays": None,
        },
    ]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (b"supplier_id,name,min_order_value\nS,x,100\n", "needs a currency"),
        (b"supplier_id,name,currency\nS,x,pounds\n", "3-letter code"),
        (b"supplier_id,name,default_lead_time_days\nS,x,2.5\n", "whole number of days"),
        (b"supplier_id,name,default_lead_time_days\nS,x,400\n", "whole number of days"),
        (b"supplier_id,name,order_weekdays\nS,x,someday\n", "order_weekdays"),
        (b"supplier_id,name\nS,x\nS,y\n", "duplicate supplier_id"),
    ],
)
def test_bad_supplier_rows_are_refused(body: bytes, message: str) -> None:
    with pytest.raises(ImportRejectedError, match=message):
        parse_suppliers(body)


def test_supply_terms_read_and_report_off_pack_moqs() -> None:
    parsed = _terms((FIXTURES / "supplier_items.csv").read_bytes())
    rows = {(r["item_id"], r["supplier_id"]): r for r in parsed.rows}  # type: ignore[attr-defined]
    assert rows[("20725", "SUP_B")] == {
        "item_id": "20725",
        "supplier_id": "SUP_B",
        "supplier_sku": "B-LB-RED",
        "pack_size": 12.0,
        "moq": 0.0,
        "unit_cost": 0.8,
        "lead_time_days": 7,
        "preferred": False,
    }
    assert rows[("72760B", "SUP_A")]["moq"] == 0.0  # empty cell: the default
    assert rows[("22993", "SUP_B")]["supplier_sku"] is None
    report = parsed.report  # type: ignore[attr-defined]
    assert report["n_preferred"] == 6
    assert report["moq_not_multiple_of_pack"]["pairs"] == ["22386:SUP_A"]


def test_an_item_keeps_one_preferred_supplier_counting_stored_terms() -> None:
    with pytest.raises(ImportRejectedError, match="only one preferred supplier"):
        _terms(b"item_id,supplier_id,preferred\n20725,SUP_A,yes\n20725,SUP_B,yes\n")
    with pytest.raises(ImportRejectedError, match="only one preferred supplier"):
        _terms(b"item_id,supplier_id,preferred\n20725,SUP_B,yes\n", {"20725": "SUP_A"})
    switched = _terms(
        b"item_id,supplier_id,preferred\n20725,SUP_B,yes\n20725,SUP_A,no\n", {"20725": "SUP_A"}
    )
    assert [r["preferred"] for r in switched.rows] == [True, False]  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (b"item_id,supplier_id,pack_size\n20725,SUP_A,2.5\n", "whole for items sold by the piece"),
        (b"item_id,supplier_id,pack_size\n20725,SUP_A,0\n", "greater than 0"),
        (b"item_id,supplier_id,moq\n20725,SUP_A,-1\n", "moq must be a number >= 0"),
        (b"item_id,supplier_id\n20725,SUP_X\n", "import the supplier first"),
        (b"item_id,supplier_id\nNOPE,SUP_A\n", "import the item first"),
        (b"item_id,supplier_id,preferred\n20725,SUP_A,maybe\n", "preferred must be"),
    ],
)
def test_bad_supply_terms_are_refused(body: bytes, message: str) -> None:
    with pytest.raises(ImportRejectedError, match=message):
        _terms(body)


def test_kg_items_may_have_fractional_packs() -> None:
    parsed = _terms(b"item_id,supplier_id,pack_size,moq\nRICE,SUP_A,2.5,5\n")
    assert parsed.rows[0]["pack_size"] == 2.5  # type: ignore[attr-defined]


def _orders(body: bytes) -> object:
    return parse_open_orders(
        body, as_of_day=SNAPSHOT_DAY, item_units=UNITS, suppliers=SUPPLIERS, stores=STORES
    )


def test_an_open_orders_snapshot_reads_with_its_day() -> None:
    parsed = _orders((FIXTURES / "open_orders.csv").read_bytes())
    rows = parsed.rows  # type: ignore[attr-defined]
    assert {r["as_of_day"] for r in rows} == {SNAPSHOT_DAY}
    assert rows[1]["qty_received"] == 24.0
    assert rows[2]["expected_day"] is None
    report = parsed.report  # type: ignore[attr-defined]
    assert report["n_orders"] == 3
    assert report["n_overdue_lines"] == 1  # PO-0990 was due on 2011-08-20
    assert report["outstanding_by_unit"] == {"piece": 40 + 24 + 12 + 12}


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("P,SUP_A,UK_ONLINE,20725,5,6,,", "more than qty_ordered"),
        ("P,SUP_A,UK_ONLINE,20725,5,0,2011-08-20,2011-08-19", "before order_day"),
        ("P,SUP_A,UK_ONLINE,20725,5,0,2011-09-01,", "after the snapshot"),
        ("P,SUP_A,UK_ONLINE,20725,0,0,,", "greater than 0"),
        ("P,SUP_A,LONDON,20725,5,0,,", "stores come from a sales import"),
        ("P,SUP_A,UK_ONLINE,20725,5,0,30/08/2011,", "YYYY-MM-DD"),
    ],
)
def test_bad_order_lines_are_refused(line: str, message: str) -> None:
    header = (
        "order_ref,supplier_id,store_id,item_id,qty_ordered,qty_received,order_day,expected_day"
    )
    with pytest.raises(ImportRejectedError, match=message):
        _orders(f"{header}\n{line}\n".encode())


def test_stock_counts_take_the_upload_day_when_undated() -> None:
    parsed = parse_stock_counts(
        (FIXTURES / "stock_counts.csv").read_bytes(),
        default_day=SNAPSHOT_DAY,
        item_units=UNITS,
        stores=STORES,
    )
    rows = parsed.rows
    assert rows[4] == {
        "store_id": "UK_ONLINE",
        "item_id": "22993",
        "counted_on": SNAPSHOT_DAY,
        "on_hand": 18.0,
        "note": None,
    }
    assert parsed.report["first_day"] == "2011-08-23"
    assert parsed.report["n_zero_counts"] == 1


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (b"store_id,item_id,on_hand\nUK_ONLINE,20725,2.5\n", "whole for items sold by the piece"),
        (b"store_id,item_id,on_hand\nUK_ONLINE,20725,-1\n", ">= 0"),
        (
            b"store_id,item_id,on_hand,counted_on\nUK_ONLINE,20725,1,\nUK_ONLINE,20725,2,2011-08-30\n",
            "duplicate counts",
        ),
    ],
)
def test_bad_counts_are_refused(body: bytes, message: str) -> None:
    with pytest.raises(ImportRejectedError, match=message):
        parse_stock_counts(body, default_day=SNAPSHOT_DAY, item_units=UNITS, stores=STORES)
