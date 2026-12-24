"""Column mapping: which column of the file holds which field.

On import, a field is read from the column the client mapped it to, or else from a column with
the field's own name. Nothing else is guessed. The preview endpoint additionally *suggests* a
mapping from common export header names (`suggest_mapping`); the client confirms it by sending
it back with the import.
"""

import re
from collections.abc import Iterable

from inventra.ingest.common import ImportRejectedError

DAILY_REQUIRED = ("date", "store_id", "item_id", "units")
DAILY_OPTIONAL = ("sell_price", "dept_id", "cat_id", "state_id", "unit", "returns_units")
LINES_REQUIRED = ("store_id", "item_id", "units")
LINES_DAY_FIELDS = ("date", "timestamp")
LINES_OPTIONAL = ("sell_price", "dept_id", "cat_id", "state_id", "unit", "is_return", "bill_id")
STOCK_REQUIRED = ("store_id", "item_id", "on_hand")
STOCK_OPTIONAL = ("on_order", "as_of_day")

ALIASES: dict[str, tuple[str, ...]] = {
    "date": (
        "date",
        "sale_date",
        "sales_date",
        "bill_date",
        "invoice_date",
        "txn_date",
        "transaction_date",
        "order_date",
        "day",
    ),
    "timestamp": (
        "timestamp",
        "datetime",
        "date_time",
        "bill_time",
        "bill_datetime",
        "invoice_datetime",
        "invoicedate",
        "transaction_time",
        "created_at",
    ),
    "store_id": (
        "store_id",
        "store",
        "store_code",
        "branch",
        "branch_id",
        "branch_code",
        "outlet",
        "outlet_id",
        "outlet_code",
        "location",
        "location_id",
        "shop",
        "shop_id",
    ),
    "item_id": (
        "item_id",
        "item",
        "item_code",
        "sku",
        "sku_id",
        "sku_code",
        "product_id",
        "product_code",
        "barcode",
        "article",
        "article_code",
        "stockcode",
        "stock_code",
    ),
    "units": (
        "units",
        "qty",
        "quantity",
        "units_sold",
        "qty_sold",
        "sold_qty",
        "quantity_sold",
    ),
    "returns_units": ("returns_units", "returns", "returned_qty", "return_qty", "qty_returned"),
    "sell_price": ("sell_price", "price", "unit_price", "selling_price", "sale_price", "rate"),
    "unit": ("unit", "uom", "unit_of_measure"),
    "is_return": (
        "is_return",
        "return",
        "return_flag",
        "txn_type",
        "transaction_type",
        "line_type",
    ),
    "bill_id": (
        "bill_id",
        "bill_no",
        "bill_number",
        "invoice_id",
        "invoice_no",
        "invoice_number",
        "invoice",
        "invoiceno",
        "receipt_no",
        "receipt_number",
        "transaction_id",
    ),
    "dept_id": ("dept_id", "department", "dept"),
    "cat_id": ("cat_id", "category", "category_id"),
    "state_id": ("state_id", "state", "region"),
    "on_hand": ("on_hand", "stock", "closing_stock", "qty_on_hand", "stock_qty"),
    "on_order": ("on_order", "open_order_qty", "ordered_qty"),
    "as_of_day": ("as_of_day", "stock_date", "count_date"),
}


def normalise(name: str) -> str:
    """Lower case, with runs of non-alphanumerics as one underscore (for alias matching)."""
    return re.sub(r"[^0-9a-z]+", "_", name.strip().lower()).strip("_")


def resolve(
    header: Iterable[str],
    mapping: dict[str, str] | None,
    required: tuple[str, ...],
    optional: tuple[str, ...],
    one_of: tuple[str, ...] = (),
) -> dict[str, str]:
    """Canonical field -> source column; unknown canonical names are refused.

    Unmapped fields are looked up under their canonical name; optional fields absent from the
    file are simply not used. With `one_of`, exactly one of those fields is used: the one that
    was mapped, else the first one present under its own name.
    """
    given = dict(mapping or {})
    unknown = sorted(set(given) - set(required) - set(optional) - set(one_of))
    if unknown:
        raise ImportRejectedError(
            "unknown fields in the column mapping", {"unknown_fields": unknown}
        )
    columns = set(header)
    out = {name: given.get(name, name) for name in required}
    if one_of:
        mapped = [name for name in one_of if name in given]
        if len(mapped) > 1:
            raise ImportRejectedError(f"map only one of {', '.join(one_of)}", {"mapped": mapped})
        present = mapped or [name for name in one_of if name in columns][:1]
        if not present:
            raise ImportRejectedError(
                f"the file needs one of the columns {', '.join(one_of)} (or map one)",
                {"missing_columns": list(one_of)},
            )
        out[present[0]] = given.get(present[0], present[0])
    out.update(
        {name: given.get(name, name) for name in optional if name in given or name in columns}
    )
    return out


def suggest(header: Iterable[str], fields: Iterable[str]) -> dict[str, str]:
    """A suggested mapping from common header names (each column used at most once)."""
    columns = list(header)
    by_name: dict[str, str] = {}
    for column in columns:
        by_name.setdefault(normalise(column), column)
    used: set[str] = set()
    out: dict[str, str] = {}
    for name in fields:
        for alias in ALIASES.get(name, (name,)):
            match = by_name.get(alias)
            if match is not None and match not in used:
                out[name] = match
                used.add(match)
                break
    return out
