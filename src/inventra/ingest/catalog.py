"""Catalog files: items and SKU aliases, read and validated like sales files (nothing stored here).

Every file is all-or-nothing: one bad row refuses it, with the row numbers. Checks that need
what is already stored (known items, units from sales history, existing aliases) take that
state as arguments, so these functions stay free of the database. `services.catalog` loads the
state, calls them and writes the rows.

**Items:** `item_id` and `name` are required; `unit` (piece, kg or l; default piece), `dept_id`,
`cat_id` and `status` (active or discontinued) are optional. Supply quantities (pack sizes,
MOQs, orders, counts) are in the item's unit, so grams and millilitres are refused here rather
than converted: write kg or l. `min_stock` and `max_stock` are an optional rule of the shop's
own, used only for items without a forecast-based quantity (mode M0): both or neither, with
0 <= min_stock <= max_stock and max_stock > 0. A file without these columns leaves stored values
unchanged.

**Aliases:** `alias_code` stands for `item_id` (reason renamed, merged, supplier_code or other).
An alias always points at a catalog item, never at another alias, and is never itself a live
item code, so an alias resolves in one step and there are no cycles. The sales import applies
aliases only when asked (`apply_item_aliases`).
"""

import hashlib
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from inventra.ingest import mapping as columns
from inventra.ingest.common import (
    REPORT_SAMPLE,
    ImportRejectedError,
    bad_rows,
    check_ids,
    parse_non_negative,
    sample,
)
from inventra.ingest.readers import read_table

PREVIEW_ROWS = 20
CATALOG_UNITS: dict[str, str] = {
    **dict.fromkeys(
        ("", "piece", "pieces", "pc", "pcs", "each", "ea", "nos", "no", "unit", "units"), "piece"
    ),
    **dict.fromkeys(("kg", "kgs", "kilo", "kilos", "kilogram", "kilograms"), "kg"),
    **dict.fromkeys(("l", "ltr", "ltrs", "litre", "litres", "liter", "liters"), "l"),
}
ITEM_STATUSES = ("active", "discontinued")
ALIAS_REASONS = ("renamed", "merged", "supplier_code", "other")
TEXT_LIMITS = {"name": 200, "note": 2000, "supplier_sku": 60}


@dataclass
class CatalogRows:
    """Validated rows of one catalog or supply file, ready to store, with a report."""

    kind: str
    rows: list[dict[str, Any]]
    report: dict[str, Any]
    content_sha256: str = ""
    mapping: dict[str, str] = field(default_factory=dict)


def read_mapped(
    raw: bytes,
    kind: str,
    column_mapping: dict[str, str] | None,
    *,
    sheet: str | None = None,
    max_rows: int = 1_000_000,
    nrows: int | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """The file's rows under canonical field names, with surrounding spaces stripped."""
    required, optional = columns.CATALOG_FIELDS[kind]
    head = read_table(raw, sheet=sheet, nrows=0)
    mapping = columns.resolve(head.header, column_mapping, required, optional)
    wanted = set(mapping.values())
    limit = max_rows + 1 if nrows is None else nrows
    frame = read_table(raw, sheet=sheet, usecols=lambda name: name in wanted, nrows=limit).frame
    missing = sorted(source for source in wanted if source not in frame.columns)
    if missing:
        raise ImportRejectedError("columns not found in the file", {"missing_columns": missing})
    if nrows is None and len(frame) > max_rows:
        raise ImportRejectedError(f"file has more than {max_rows:,} rows", {"max_rows": max_rows})
    if frame.empty:
        raise ImportRejectedError("file has no data rows")
    frame = frame[list(mapping.values())].rename(
        columns={source: name for name, source in mapping.items()}
    )
    for name in frame.columns:
        frame[name] = frame[name].str.strip()
    check_ids(frame)
    for name, limit_chars in TEXT_LIMITS.items():
        if name in frame:
            bad = frame[name].str.len() > limit_chars
            if bad.any():
                raise ImportRejectedError(
                    f"{name} must be at most {limit_chars} characters", {"rows": bad_rows(bad)}
                )
    return frame.reset_index(drop=True), mapping


def suggest_mapping(raw: bytes, kind: str, *, sheet: str | None = None) -> dict[str, str]:
    """A suggested column mapping from common header names (only a suggestion)."""
    required, optional = columns.CATALOG_FIELDS[kind]
    header = read_table(raw, sheet=sheet, nrows=0).header
    return columns.suggest(header, (*required, *optional))


def file_sha256(raw: bytes) -> str:
    """SHA-256 of the uploaded bytes (recorded with every accepted file)."""
    return hashlib.sha256(raw).hexdigest()


def refuse_duplicates(frame: pd.DataFrame, keys: list[str], what: str) -> None:
    """Refuse a file that lists the same key twice."""
    duplicated = frame.duplicated(keys, keep=False)
    if duplicated.any():
        raise ImportRejectedError(f"duplicate {what} in the file", {"rows": bad_rows(duplicated)})


def refuse_unknown(frame: pd.DataFrame, name: str, known: set[str], hint: str) -> None:
    """Refuse rows that reference something not stored yet."""
    unknown = ~frame[name].isin(known)
    if unknown.any():
        raise ImportRejectedError(
            f"unknown {name}: {hint}",
            {
                "rows": bad_rows(unknown),
                "values": sample(sorted(set(frame.loc[unknown, name]))),
            },
        )


def optional_text(frame: pd.DataFrame, name: str) -> pd.Series:
    """A text column as strings, with empty cells (or a missing column) as None."""
    if name not in frame:
        return pd.Series([None] * len(frame), index=frame.index, dtype=object)
    values = frame[name].astype(object)
    return values.where(values != "", None)


def _min_max(frame: pd.DataFrame) -> list[tuple[float | None, float | None]] | None:
    """The optional (min_stock, max_stock) per row; None when the file has neither column."""
    if "min_stock" not in frame and "max_stock" not in frame:
        return None
    empty = pd.Series("", index=frame.index)
    low_text = frame.get("min_stock", empty)
    high_text = frame.get("max_stock", empty)
    one_only = (low_text == "") != (high_text == "")
    if one_only.any():
        raise ImportRejectedError(
            "min_stock and max_stock go together: give both or neither",
            {"rows": bad_rows(one_only)},
        )
    given = low_text != ""
    low = parse_non_negative(low_text.where(given, "0"), "min_stock", integer=False)
    high = parse_non_negative(high_text.where(given, "0"), "max_stock", integer=False)
    bad = given & ((low > high) | (high <= 0))
    if bad.any():
        raise ImportRejectedError(
            "max_stock must be above 0 and at least min_stock", {"rows": bad_rows(bad)}
        )
    return [
        (float(lo), float(hi)) if g else (None, None)
        for g, lo, hi in zip(given, low, high, strict=True)
    ]


def parse_items(
    raw: bytes,
    *,
    series_units: dict[str, set[str]],
    alias_codes: set[str],
    column_mapping: dict[str, str] | None = None,
    sheet: str | None = None,
    max_rows: int = 1_000_000,
    nrows: int | None = None,
) -> CatalogRows:
    """Validate an items file. `series_units`: units each item already has in sales history."""
    frame, mapping = read_mapped(
        raw, "items", column_mapping, sheet=sheet, max_rows=max_rows, nrows=nrows
    )
    refuse_duplicates(frame, ["item_id"], "item_id")
    empty_name = frame["name"] == ""
    if empty_name.any():
        raise ImportRejectedError("name must not be empty", {"rows": bad_rows(empty_name)})
    raw_unit = frame["unit"] if "unit" in frame else pd.Series("", index=frame.index)
    key = raw_unit.str.lower()
    unit = key.map(CATALOG_UNITS)
    if unit.isna().any():
        bad = unit.isna()
        message = "unit must be piece, kg or l"
        if key[bad].isin(("g", "gm", "gms", "gram", "grams", "ml", "millilitre")).any():
            message += "; supply quantities use the item's unit, so write kg or l, not g or ml"
        raise ImportRejectedError(message, {"rows": bad_rows(bad)})
    clash = pd.Series(
        [
            bool(series_units.get(i)) and u not in series_units[i]
            for i, u in zip(frame["item_id"], unit, strict=True)
        ],
        index=frame.index,
    )
    if clash.any():
        raise ImportRejectedError(
            "unit differs from the unit this item has in imported sales",
            {
                "rows": bad_rows(clash),
                "items": {
                    i: sorted(series_units[i]) for i in list(frame.loc[clash, "item_id"])[:10]
                },
            },
        )
    is_alias = frame["item_id"].isin(alias_codes)
    if is_alias.any():
        raise ImportRejectedError(
            "item_id is already an alias of another item; send the item it stands for",
            {"rows": bad_rows(is_alias), "values": sample(frame.loc[is_alias, "item_id"])},
        )
    status = (
        frame["status"].str.lower().replace("", "active")
        if "status" in frame
        else pd.Series("active", index=frame.index)
    )
    bad_status = ~status.isin(ITEM_STATUSES)
    if bad_status.any():
        raise ImportRejectedError(
            "status must be active or discontinued", {"rows": bad_rows(bad_status)}
        )
    dept = optional_text(frame, "dept_id")
    cat = optional_text(frame, "cat_id")
    rows = [
        {"item_id": i, "name": n, "unit": u, "dept_id": d, "cat_id": c, "status": s}
        for i, n, u, d, c, s in zip(
            frame["item_id"], frame["name"], unit, dept, cat, status, strict=True
        )
    ]
    rules = _min_max(frame)
    if rules is not None:
        for row, (low, high) in zip(rows, rules, strict=True):
            row["min_stock"], row["max_stock"] = low, high
    report = {
        "n_rows": len(rows),
        "items_by_unit": {str(k): int(v) for k, v in unit.value_counts().items()},
        "n_discontinued": int((status == "discontinued").sum()),
        "n_with_min_max": 0 if rules is None else sum(h is not None for _, h in rules),
    }
    return CatalogRows("items", rows, report, file_sha256(raw), mapping)


def parse_aliases(
    raw: bytes,
    *,
    items: set[str],
    existing: dict[str, str],
    column_mapping: dict[str, str] | None = None,
    sheet: str | None = None,
    max_rows: int = 1_000_000,
    nrows: int | None = None,
) -> CatalogRows:
    """Validate an aliases file against the catalog `items` and the `existing` aliases."""
    frame, mapping = read_mapped(
        raw, "item-aliases", column_mapping, sheet=sheet, max_rows=max_rows, nrows=nrows
    )
    refuse_duplicates(frame, ["alias_code"], "alias_code")
    same = frame["alias_code"] == frame["item_id"]
    if same.any():
        raise ImportRejectedError("an alias cannot stand for itself", {"rows": bad_rows(same)})
    live = frame["alias_code"].isin(items)
    if live.any():
        raise ImportRejectedError(
            "alias_code is a live catalog item; an item code cannot also be an alias",
            {"rows": bad_rows(live), "values": sample(frame.loc[live, "alias_code"])},
        )
    after = {**existing, **dict(zip(frame["alias_code"], frame["item_id"], strict=True))}
    chained = frame["item_id"].isin(set(after))
    if chained.any():
        raise ImportRejectedError(
            "item_id is itself an alias; point the alias at the item it finally stands for",
            {"rows": bad_rows(chained), "values": sample(frame.loc[chained, "item_id"])},
        )
    refuse_unknown(frame, "item_id", items, "import the item first")
    reason = (
        frame["reason"].str.lower().replace("", "renamed")
        if "reason" in frame
        else pd.Series("renamed", index=frame.index)
    )
    bad_reason = ~reason.isin(ALIAS_REASONS)
    if bad_reason.any():
        raise ImportRejectedError(
            f"reason must be one of {', '.join(ALIAS_REASONS)}", {"rows": bad_rows(bad_reason)}
        )
    note = optional_text(frame, "note")
    rows = [
        {"alias_code": a, "item_id": i, "reason": r, "note": n}
        for a, i, r, n in zip(frame["alias_code"], frame["item_id"], reason, note, strict=True)
    ]
    moved = sorted(a for a in frame["alias_code"] if a in existing and existing[a] != after[a])
    report = {
        "n_rows": len(rows),
        "by_reason": {str(k): int(v) for k, v in reason.value_counts().items()},
        "retargeted": {"count": len(moved), "aliases": moved[:REPORT_SAMPLE]},
    }
    return CatalogRows("item-aliases", rows, report, file_sha256(raw), mapping)
