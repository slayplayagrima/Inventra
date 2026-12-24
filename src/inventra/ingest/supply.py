"""Supply files: suppliers, supply terms, open orders and stock counts (nothing stored here).

Read like the catalog files (`ingest.catalog`): all-or-nothing, row numbers on every refusal,
and stored state passed in as arguments.

**Suppliers:** `supplier_id` and `name`; optional `currency` (3 letters), `min_order_value`
(needs a currency), `default_lead_time_days` (0-365) and `order_weekdays` (such as MON,THU).

**Supply terms** (`supplier-items`): one row per item and supplier, with optional
`supplier_sku`, `pack_size` (> 0, default 1), `moq` (>= 0, default 0), `unit_cost` (>= 0, per
item unit, in the supplier's currency), `lead_time_days` (overrides the supplier default) and
`preferred` (at most one preferred supplier per item, counting terms already stored). Quantities
are in the item's catalog unit and must be whole for items sold by the piece. An MOQ that is not
a multiple of the pack size is accepted and listed in the report.

**Open orders:** each file is the full list of orders open on `as_of_day` (a snapshot); the
snapshot with the newest `as_of_day` is current, and older ones are kept. Each line has
`order_ref`, `supplier_id`, `store_id`, `item_id` and `qty_ordered` (> 0), and optionally
`qty_received` (<= ordered), `order_day` and `expected_day` (not before `order_day`).

**Stock counts:** `store_id`, `item_id`, `on_hand` (>= 0, whole for pieces), optional
`counted_on` (default: the day given with the upload) and `note`. Counts are appended; the
newest count per store and item is current.

Stores must already exist from a sales import, and items and suppliers from their own files,
so a typo cannot create a phantom store, item or supplier.
"""

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from inventra.ingest.catalog import (
    CatalogRows,
    file_sha256,
    optional_text,
    read_mapped,
    refuse_duplicates,
    refuse_unknown,
)
from inventra.ingest.common import (
    REPORT_SAMPLE,
    ImportRejectedError,
    bad_rows,
    parse_dates,
    parse_non_negative,
)
from inventra.ingest.sales import WEEKDAYS, closed_weekdays_parse

MAX_LEAD_TIME_DAYS = 365
TRUE = frozenset({"1", "true", "yes", "y", "preferred", "primary"})
FALSE = frozenset({"", "0", "false", "no", "n"})


def _numbers(frame: pd.DataFrame, name: str, default: float | None) -> pd.Series:
    """A non-negative number column; empty cells (or no column) take `default`."""
    if name not in frame:
        return pd.Series(default, index=frame.index, dtype="float64")
    text = frame[name]
    empty = text == ""
    if default is None and empty.all():
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    parsed = parse_non_negative(text.where(~empty, "0"), name, integer=False)
    return parsed.where(~empty, np.nan if default is None else default)


def _days(frame: pd.DataFrame, name: str, default: int | None) -> pd.Series:
    """Whole days 0-365; empty cells take `default` (None stays missing)."""
    values = _numbers(frame, name, None if default is None else float(default))
    bad = values.notna() & ((values % 1 != 0) | (values > MAX_LEAD_TIME_DAYS))
    if bad.any():
        raise ImportRejectedError(
            f"{name} must be a whole number of days from 0 to {MAX_LEAD_TIME_DAYS}",
            {"rows": bad_rows(bad)},
        )
    return values


def _whole_for_pieces(
    values: pd.Series, units: pd.Series, name: str, *, positive: bool = False
) -> None:
    piece = units == "piece"
    bad = piece & values.notna() & (values % 1 != 0)
    if bad.any():
        raise ImportRejectedError(
            f"{name} must be whole for items sold by the piece", {"rows": bad_rows(bad)}
        )
    if positive:
        zero = values <= 0
        if zero.any():
            raise ImportRejectedError(f"{name} must be greater than 0", {"rows": bad_rows(zero)})


def _optional_int(value: float) -> int | None:
    return None if pd.isna(value) else int(value)


def _optional_float(value: float) -> float | None:
    return None if pd.isna(value) else float(value)


def parse_suppliers(
    raw: bytes,
    *,
    column_mapping: dict[str, str] | None = None,
    sheet: str | None = None,
    max_rows: int = 1_000_000,
    nrows: int | None = None,
) -> CatalogRows:
    """Validate a suppliers file."""
    frame, mapping = read_mapped(
        raw, "suppliers", column_mapping, sheet=sheet, max_rows=max_rows, nrows=nrows
    )
    refuse_duplicates(frame, ["supplier_id"], "supplier_id")
    empty_name = frame["name"] == ""
    if empty_name.any():
        raise ImportRejectedError("name must not be empty", {"rows": bad_rows(empty_name)})
    currency = optional_text(frame, "currency").map(
        lambda v: v.upper() if isinstance(v, str) else v
    )
    bad_currency = currency.notna() & ~currency.astype(str).str.fullmatch(r"[A-Z]{3}")
    if bad_currency.any():
        raise ImportRejectedError(
            "currency must be a 3-letter code such as GBP or INR", {"rows": bad_rows(bad_currency)}
        )
    min_value = _numbers(frame, "min_order_value", None)
    no_currency = min_value.notna() & currency.isna()
    if no_currency.any():
        raise ImportRejectedError(
            "min_order_value needs a currency", {"rows": bad_rows(no_currency)}
        )
    lead = _days(frame, "default_lead_time_days", None)
    weekdays: list[str | None] = []
    if "order_weekdays" in frame:
        for number, text in enumerate(frame["order_weekdays"], start=1):
            try:
                days = closed_weekdays_parse(text) if text != "" else ()
            except ImportRejectedError as exc:
                raise ImportRejectedError(
                    "order_weekdays must list weekdays such as MON or MON,THU",
                    {"rows": [number]},
                ) from exc
            weekdays.append(",".join(WEEKDAYS[d] for d in days) or None)
    else:
        weekdays = [None] * len(frame)
    rows = [
        {
            "supplier_id": s,
            "name": n,
            "currency": c,
            "min_order_value": _optional_float(m),
            "default_lead_time_days": _optional_int(lt),
            "order_weekdays": w,
        }
        for s, n, c, m, lt, w in zip(
            frame["supplier_id"], frame["name"], currency, min_value, lead, weekdays, strict=True
        )
    ]
    report = {
        "n_rows": len(rows),
        "n_without_lead_time": int(lead.isna().sum()),
        "currencies": sorted({str(c) for c in currency.dropna()}),
    }
    return CatalogRows("suppliers", rows, report, file_sha256(raw), mapping)


def parse_supplier_items(
    raw: bytes,
    *,
    item_units: dict[str, str],
    suppliers: set[str],
    preferred_now: dict[str, str],
    column_mapping: dict[str, str] | None = None,
    sheet: str | None = None,
    max_rows: int = 1_000_000,
    nrows: int | None = None,
) -> CatalogRows:
    """Validate supply terms. `preferred_now`: item -> its stored preferred supplier."""
    frame, mapping = read_mapped(
        raw, "supplier-items", column_mapping, sheet=sheet, max_rows=max_rows, nrows=nrows
    )
    refuse_duplicates(frame, ["item_id", "supplier_id"], "item and supplier pairs")
    refuse_unknown(frame, "item_id", set(item_units), "import the item first")
    refuse_unknown(frame, "supplier_id", suppliers, "import the supplier first")
    units = frame["item_id"].map(item_units)
    pack = _numbers(frame, "pack_size", 1.0)
    _whole_for_pieces(pack, units, "pack_size", positive=True)
    moq = _numbers(frame, "moq", 0.0)
    _whole_for_pieces(moq, units, "moq")
    cost = _numbers(frame, "unit_cost", None)
    lead = _days(frame, "lead_time_days", None)
    if "preferred" in frame:
        flag = frame["preferred"].str.lower()
        bad = ~flag.isin(TRUE | FALSE)
        if bad.any():
            raise ImportRejectedError(
                "preferred must be yes/no, true/false, 1/0 or empty", {"rows": bad_rows(bad)}
            )
        preferred = flag.isin(TRUE)
    else:
        preferred = pd.Series(False, index=frame.index)
    # the stored state after this file: a file row replaces the stored row for its pair
    after = dict(preferred_now)
    pairs = list(zip(frame["item_id"], frame["supplier_id"], preferred.tolist(), strict=True))
    for item, supplier, is_preferred in pairs:
        if not is_preferred and after.get(item) == supplier:
            del after[item]
    clash: list[int] = []
    for number, (item, supplier, is_preferred) in enumerate(pairs, start=1):
        if not is_preferred:
            continue
        if item in after and after[item] != supplier:
            clash.append(number)
        after[item] = supplier
    if clash:
        raise ImportRejectedError(
            "an item can have only one preferred supplier (counting terms already stored); "
            "send preferred=no for the other supplier",
            {"rows": clash[:REPORT_SAMPLE]},
        )
    off_pack = (moq > 0) & ((moq / pack) % 1 > 1e-9)
    sku = optional_text(frame, "supplier_sku")
    rows = [
        {
            "item_id": i,
            "supplier_id": s,
            "supplier_sku": k,
            "pack_size": float(p),
            "moq": float(m),
            "unit_cost": _optional_float(c),
            "lead_time_days": _optional_int(lt),
            "preferred": bool(f),
        }
        for i, s, k, p, m, c, lt, f in zip(
            frame["item_id"],
            frame["supplier_id"],
            sku,
            pack,
            moq,
            cost,
            lead,
            preferred,
            strict=True,
        )
    ]
    off = frame.loc[off_pack, ["item_id", "supplier_id"]]
    report = {
        "n_rows": len(rows),
        "n_preferred": int(preferred.sum()),
        "n_without_cost": int(cost.isna().sum()),
        "moq_not_multiple_of_pack": {
            "count": len(off),
            "pairs": [f"{i}:{s}" for i, s in off.itertuples(index=False)][:REPORT_SAMPLE],
            "note": "accepted; the planner will order at least the MOQ in whole packs",
        },
    }
    return CatalogRows("supplier-items", rows, report, file_sha256(raw), mapping)


def parse_open_orders(
    raw: bytes,
    *,
    as_of_day: date,
    item_units: dict[str, str],
    suppliers: set[str],
    stores: set[str],
    column_mapping: dict[str, str] | None = None,
    date_format: str | None = None,
    sheet: str | None = None,
    max_rows: int = 1_000_000,
    nrows: int | None = None,
) -> CatalogRows:
    """Validate an open-orders snapshot taken on `as_of_day`."""
    frame, mapping = read_mapped(
        raw, "open-orders", column_mapping, sheet=sheet, max_rows=max_rows, nrows=nrows
    )
    refuse_duplicates(frame, ["order_ref", "store_id", "item_id"], "order lines")
    refuse_unknown(frame, "store_id", stores, "stores come from a sales import")
    refuse_unknown(frame, "item_id", set(item_units), "import the item first")
    refuse_unknown(frame, "supplier_id", suppliers, "import the supplier first")
    units = frame["item_id"].map(item_units)
    ordered = _numbers(frame, "qty_ordered", None)
    if ordered.isna().any():
        raise ImportRejectedError(
            "qty_ordered must not be empty", {"rows": bad_rows(ordered.isna())}
        )
    _whole_for_pieces(ordered, units, "qty_ordered", positive=True)
    received = _numbers(frame, "qty_received", 0.0)
    _whole_for_pieces(received, units, "qty_received")
    over = received > ordered
    if over.any():
        raise ImportRejectedError("qty_received is more than qty_ordered", {"rows": bad_rows(over)})
    order_day = _optional_days(frame, "order_day", date_format)
    expected = _optional_days(frame, "expected_day", date_format)
    early = order_day.notna() & expected.notna() & (expected < order_day)
    if early.any():
        raise ImportRejectedError("expected_day is before order_day", {"rows": bad_rows(early)})
    future = order_day.notna() & (order_day > pd.Timestamp(as_of_day))
    if future.any():
        raise ImportRejectedError(
            "order_day is after the snapshot's as_of_day", {"rows": bad_rows(future)}
        )
    rows = [
        {
            "as_of_day": as_of_day,
            "order_ref": ref,
            "supplier_id": sup,
            "store_id": st,
            "item_id": it,
            "qty_ordered": float(q),
            "qty_received": float(r),
            "order_day": None if pd.isna(od) else od.date(),
            "expected_day": None if pd.isna(ed) else ed.date(),
        }
        for ref, sup, st, it, q, r, od, ed in zip(
            frame["order_ref"],
            frame["supplier_id"],
            frame["store_id"],
            frame["item_id"],
            ordered,
            received,
            order_day,
            expected,
            strict=True,
        )
    ]
    overdue = expected.notna() & (expected < pd.Timestamp(as_of_day)) & (received < ordered)
    report = {
        "n_rows": len(rows),
        "as_of_day": str(as_of_day),
        "n_orders": int(frame["order_ref"].nunique()),
        "n_without_expected_day": int(expected.isna().sum()),
        "n_overdue_lines": int(overdue.sum()),
        "outstanding_by_unit": {
            str(u): round(float((ordered - received)[units == u].sum()), 6)
            for u in sorted(set(units))
        },
        "note": "this file replaces the open orders as of its day; older snapshots are kept",
    }
    return CatalogRows("open-orders", rows, report, file_sha256(raw), mapping)


def _optional_days(frame: pd.DataFrame, name: str, date_format: str | None) -> pd.Series:
    if name not in frame:
        return pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    text = frame[name]
    empty = text == ""
    parsed = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    if (~empty).any():
        parsed[~empty] = parse_dates(text[~empty], name, date_format)
    return parsed


def parse_stock_counts(
    raw: bytes,
    *,
    default_day: date,
    item_units: dict[str, str],
    stores: set[str],
    column_mapping: dict[str, str] | None = None,
    date_format: str | None = None,
    sheet: str | None = None,
    max_rows: int = 1_000_000,
    nrows: int | None = None,
) -> CatalogRows:
    """Validate dated stock counts (`default_day` for rows without `counted_on`)."""
    frame, mapping = read_mapped(
        raw, "stock-counts", column_mapping, sheet=sheet, max_rows=max_rows, nrows=nrows
    )
    refuse_unknown(frame, "store_id", stores, "stores come from a sales import")
    refuse_unknown(frame, "item_id", set(item_units), "import the item first")
    units = frame["item_id"].map(item_units)
    on_hand = _numbers(frame, "on_hand", None)
    if on_hand.isna().any():
        raise ImportRejectedError("on_hand must not be empty", {"rows": bad_rows(on_hand.isna())})
    _whole_for_pieces(on_hand, units, "on_hand")
    counted = _optional_days(frame, "counted_on", date_format).fillna(pd.Timestamp(default_day))
    work = frame.assign(counted_on=counted)
    refuse_duplicates(
        work, ["store_id", "item_id", "counted_on"], "counts for one store, item and day"
    )
    note = optional_text(frame, "note")
    rows = [
        {
            "store_id": st,
            "item_id": it,
            "counted_on": day.date(),
            "on_hand": float(q),
            "note": n,
        }
        for st, it, day, q, n in zip(
            frame["store_id"], frame["item_id"], counted, on_hand, note, strict=True
        )
    ]
    report: dict[str, Any] = {
        "n_rows": len(rows),
        "first_day": str(counted.min().date()),
        "last_day": str(counted.max().date()),
        "n_stores": int(frame["store_id"].nunique()),
        "n_items": int(frame["item_id"].nunique()),
        "n_zero_counts": int((on_hand == 0).sum()),
    }
    return CatalogRows("stock-counts", rows, report, file_sha256(raw), mapping)
