"""Stock imports: current on-hand (and on-order) counts for the series of one dataset."""

from dataclasses import dataclass
from datetime import date
from typing import Any

from inventra.ingest import mapping as columns
from inventra.ingest.common import (
    REPORT_SAMPLE,
    ImportRejectedError,
    bad_rows,
    check_ids,
    parse_dates,
    parse_non_negative,
)
from inventra.ingest.readers import read_table


@dataclass
class StockImport:
    """Validated stock rows keyed by dataset series id."""

    rows: list[dict[str, Any]]


def import_stock(
    raw: bytes,
    series_lookup: dict[tuple[str, str], str],
    default_day: date,
    *,
    column_mapping: dict[str, str] | None = None,
    max_rows: int = 1_000_000,
) -> StockImport:
    """Validate a stock file (store_id, item_id, on_hand[, on_order, as_of_day]).

    CSV or .xlsx, read like sales files. Every (store, item) must be a series of the target
    dataset; otherwise the file is refused so a typo cannot silently leave an item without stock.
    """
    head = read_table(raw, nrows=0)
    mapping = columns.resolve(
        head.header, column_mapping, columns.STOCK_REQUIRED, columns.STOCK_OPTIONAL
    )
    wanted = set(mapping.values())
    frame = read_table(raw, usecols=lambda name: name in wanted, nrows=max_rows + 1).frame
    missing = sorted(source for source in wanted if source not in frame.columns)
    if missing:
        raise ImportRejectedError("columns not found in the file", {"missing_columns": missing})
    if len(frame) > max_rows:
        raise ImportRejectedError(f"file has more than {max_rows:,} rows", {"max_rows": max_rows})
    if frame.empty:
        raise ImportRejectedError("file has no data rows")
    frame = frame.rename(columns={source: name for name, source in mapping.items()})
    check_ids(frame)
    frame["on_hand"] = parse_non_negative(frame["on_hand"], "on_hand", integer=False)
    if "on_order" in frame:
        frame["on_order"] = parse_non_negative(frame["on_order"], "on_order", integer=False)
    else:
        frame["on_order"] = 0.0
    if "as_of_day" in frame:
        frame["as_of_day"] = parse_dates(frame["as_of_day"], "as_of_day").dt.date
    else:
        frame["as_of_day"] = default_day
    duplicated = frame.duplicated(["store_id", "item_id", "as_of_day"], keep=False)
    if duplicated.any():
        raise ImportRejectedError(
            "duplicate stock rows for the same store, item and day",
            {"rows": bad_rows(duplicated)},
        )
    keys = list(zip(frame["store_id"], frame["item_id"], strict=True))
    unknown = sorted({f"{s}:{i}" for s, i in keys if (s, i) not in series_lookup})
    if unknown:
        raise ImportRejectedError(
            "stock rows for store x item pairs that are not series of this dataset",
            {"count": len(unknown), "pairs": unknown[:REPORT_SAMPLE]},
        )
    rows = [
        {
            "series_id": series_lookup[key],
            "on_hand": float(on_hand),
            "on_order": float(on_order),
            "as_of_day": day,
        }
        for key, on_hand, on_order, day in zip(
            keys, frame["on_hand"], frame["on_order"], frame["as_of_day"], strict=True
        )
    ]
    return StockImport(rows=rows)
