"""Client sales and stock imports: validation, explicit missing-day policy and gap reporting.

A sales import is a long CSV with one row per (store, item, date) that was recorded. Rows that
are absent are never silently treated as zero demand. Every absent day of every store x item
pair that appears in the file is classified:

- `prelaunch`: before the pair's first row. Stored as missing and masked.
- `store_gap`: a day after a store's first row with no rows for any item of that store
  (closed, or data not delivered), up to the last day of the file. Always stored as missing,
  whatever the policy. More than `closure_day_allowance` such days in one store rejects the
  import.
- `item_gap` / `trailing_gap`: a day after the pair's first row (between rows, or after its last
  row) while the store has data. These follow the required `missing_day_policy`:
  - `zero`: the client states absent rows mean no sales; stored as 0 with status
    `zero_filled`, so the provenance is visible;
  - `missing`: stored as missing (NULL) and masked in fitting.

Store x item pairs that never appear are not created; their count is reported as "no history".
The missing share (missing days over post-launch days) is checked per series and overall: a
series above `max_missing_share` is excluded and listed as "too sparse"; an overall share above
it rejects the import. The densified panel (pairs x days) is capped at `max_panel_rows`.

The dataset id is a SHA-256 over the normalised content plus the column mapping, the policy and
the thresholds, so the same data imported under different rules is a different dataset.
"""

import hashlib
import io
import json
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

import numpy as np
import pandas as pd

from inventra.config import Settings

MissingDayPolicy = Literal["zero", "missing"]
SALES_FIELDS = ("date", "store_id", "item_id", "units")
OPTIONAL_SALES_FIELDS = ("sell_price", "dept_id", "cat_id", "state_id")
STOCK_FIELDS = ("store_id", "item_id", "on_hand")
OPTIONAL_STOCK_FIELDS = ("on_order", "as_of_day")
ID_LIMITS = {"store_id": 20, "item_id": 60, "dept_id": 40, "cat_id": 40, "state_id": 10}
REPORT_SAMPLE = 50
IMPORT_VERSION = 1


class ImportRejectedError(ValueError):
    """The file was refused. `details` explains why (safe to show to the client)."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = details or {}


@dataclass(frozen=True)
class ImportLimits:
    """Thresholds that decide whether an import is accepted (part of the dataset hash)."""

    max_import_rows: int = 1_000_000
    max_panel_rows: int = 3_000_000
    closure_day_allowance: int = 7
    max_missing_share: float = 0.20

    @classmethod
    def from_settings(cls, settings: Settings) -> "ImportLimits":
        """Limits configured for this deployment."""
        return cls(
            max_import_rows=settings.max_import_rows,
            max_panel_rows=settings.max_panel_rows,
            closure_day_allowance=settings.closure_day_allowance,
            max_missing_share=settings.max_missing_share,
        )


@dataclass
class SalesImport:
    """A validated sales import ready for `batch.load_dataset`."""

    dataset_id: str
    panel: pd.DataFrame
    gap_report: dict[str, Any]
    column_mapping: dict[str, str]
    policy: MissingDayPolicy
    limits: ImportLimits
    content_sha256: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _sample(values: Any) -> list[str]:
    return [str(v) for v in list(values)[:REPORT_SAMPLE]]


def _read_csv(raw: bytes, mapping: dict[str, str], max_rows: int) -> pd.DataFrame:
    """Read the mapped columns as strings, refusing files above the row limit."""
    try:
        frame = pd.read_csv(
            io.BytesIO(raw),
            dtype=str,
            keep_default_na=False,
            usecols=lambda name: name in set(mapping.values()),
            nrows=max_rows + 1,
        )
    except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ImportRejectedError(f"file is not a readable CSV: {exc}") from exc
    missing = sorted(source for source in set(mapping.values()) if source not in frame.columns)
    if missing:
        raise ImportRejectedError("columns not found in the file", {"missing_columns": missing})
    if len(frame) > max_rows:
        raise ImportRejectedError(f"file has more than {max_rows:,} rows", {"max_rows": max_rows})
    if frame.empty:
        raise ImportRejectedError("file has no data rows")
    return frame.rename(columns={source: name for name, source in mapping.items()})


def _header(raw: bytes) -> list[str]:
    try:
        return [str(c) for c in pd.read_csv(io.BytesIO(raw), nrows=0).columns]
    except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ImportRejectedError(f"file is not a readable CSV: {exc}") from exc


def _resolve_mapping(
    raw: bytes,
    mapping: dict[str, str] | None,
    required: tuple[str, ...],
    optional: tuple[str, ...],
) -> dict[str, str]:
    """Canonical field -> source column; unknown canonical names are refused.

    Unmapped fields are looked up under their canonical name; optional fields absent from the
    file are simply not used.
    """
    given = dict(mapping or {})
    unknown = sorted(set(given) - set(required) - set(optional))
    if unknown:
        raise ImportRejectedError(
            "unknown fields in the column mapping", {"unknown_fields": unknown}
        )
    out = {name: given.get(name, name) for name in required}
    header = set(_header(raw))
    out.update(
        {name: given.get(name, name) for name in optional if name in given or name in header}
    )
    return out


def _bad_rows(mask: pd.Series) -> list[int]:
    """1-based data-row numbers (header excluded) where `mask` is true."""
    return [int(i) + 1 for i in np.flatnonzero(mask.to_numpy())[:REPORT_SAMPLE]]


def _check_ids(frame: pd.DataFrame) -> None:
    for name, limit in ID_LIMITS.items():
        if name not in frame:
            continue
        values = frame[name].str.strip()
        bad = (values == "") | (values.str.len() > limit) | values.str.contains(":", regex=False)
        if bad.any():
            raise ImportRejectedError(
                f"{name} must be 1-{limit} characters without ':'", {"rows": _bad_rows(bad)}
            )
        frame[name] = values


def _parse_dates(values: pd.Series, name: str) -> pd.Series:
    parsed = pd.to_datetime(values.str.strip(), format="%Y-%m-%d", errors="coerce")
    if parsed.isna().any():
        raise ImportRejectedError(
            f"{name} must be a date in YYYY-MM-DD format", {"rows": _bad_rows(parsed.isna())}
        )
    return parsed


def _parse_non_negative(values: pd.Series, name: str, *, integer: bool) -> pd.Series:
    parsed = pd.to_numeric(values.str.strip(), errors="coerce")
    bad = parsed.isna() | (parsed < 0) | ~np.isfinite(parsed)
    if integer:
        bad |= parsed.fillna(0) % 1 != 0
    if bad.any():
        kind = "a whole number" if integer else "a number"
        raise ImportRejectedError(f"{name} must be {kind} >= 0", {"rows": _bad_rows(bad)})
    return parsed.astype("float64")


def _content_hash(
    rows: pd.DataFrame, mapping: dict[str, str], policy: str, limits: ImportLimits
) -> tuple[str, str]:
    """(content SHA-256, dataset id) over normalised rows, mapping, policy and thresholds."""
    columns = [
        "store_id",
        "item_id",
        "date",
        "units",
        "sell_price",
        "dept_id",
        "cat_id",
        "state_id",
    ]
    normal = rows[columns].copy()
    normal["date"] = normal["date"].dt.strftime("%Y-%m-%d")
    normal["units"] = normal["units"].astype("int64")
    normal = normal.sort_values(["store_id", "item_id", "date"], kind="stable")
    content = hashlib.sha256(normal.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    rules = {
        "import_version": IMPORT_VERSION,
        "content_sha256": content,
        "column_mapping": dict(sorted(mapping.items())),
        "missing_day_policy": policy,
        "closure_day_allowance": limits.closure_day_allowance,
        "max_missing_share": limits.max_missing_share,
    }
    return content, hashlib.sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest()


def import_sales(
    raw: bytes,
    *,
    missing_day_policy: MissingDayPolicy,
    column_mapping: dict[str, str] | None = None,
    limits: ImportLimits | None = None,
) -> SalesImport:
    """Validate a sales CSV and build a dense panel with explicit day statuses."""
    if missing_day_policy not in ("zero", "missing"):
        raise ImportRejectedError("missing_day_policy must be 'zero' or 'missing'")
    limits = limits or ImportLimits()
    mapping = _resolve_mapping(raw, column_mapping, SALES_FIELDS, OPTIONAL_SALES_FIELDS)
    frame = _read_csv(raw, mapping, limits.max_import_rows)
    _check_ids(frame)
    frame["date"] = _parse_dates(frame["date"], "date")
    frame["units"] = _parse_non_negative(frame["units"], "units", integer=True)
    if "sell_price" in frame:
        blank = frame["sell_price"].str.strip() == ""
        price = frame["sell_price"].where(~blank, "0")
        frame["sell_price"] = _parse_non_negative(price, "sell_price", integer=False).where(
            ~blank, np.nan
        )
    else:
        frame["sell_price"] = np.nan
    for name, default in (("dept_id", "unknown"), ("cat_id", "unknown"), ("state_id", "-")):
        if name not in frame:
            frame[name] = default
    duplicated = frame.duplicated(["store_id", "item_id", "date"], keep=False)
    if duplicated.any():
        raise ImportRejectedError(
            "duplicate rows for the same store, item and date", {"rows": _bad_rows(duplicated)}
        )
    conflicting = frame.groupby("item_id")[["dept_id", "cat_id"]].nunique().max(axis=1) > 1
    if conflicting.any():
        raise ImportRejectedError(
            "an item has more than one dept_id or cat_id",
            {"items": _sample(conflicting[conflicting].index)},
        )

    first_day = frame["date"].min()
    n_days = int((frame["date"].max() - first_day).days) + 1
    pairs = (
        frame[["store_id", "item_id"]]
        .drop_duplicates()
        .sort_values(["store_id", "item_id"])
        .reset_index(drop=True)
    )
    n_pairs = len(pairs)
    if n_pairs * n_days > limits.max_panel_rows:
        raise ImportRejectedError(
            f"the densified panel would have {n_pairs * n_days:,} rows ({n_pairs:,} store x item "
            f"pairs x {n_days:,} days), above the limit of {limits.max_panel_rows:,}; import a "
            "shorter date range or fewer items",
            {"panel_rows": n_pairs * n_days, "max_panel_rows": limits.max_panel_rows},
        )

    content_sha, dataset_id = _content_hash(frame, mapping, missing_day_policy, limits)
    pair_index = {(s, i): k for k, (s, i) in enumerate(pairs.itertuples(index=False))}
    row_pair = np.array(
        [pair_index[(s, i)] for s, i in zip(frame["store_id"], frame["item_id"], strict=True)]
    )
    row_day = (frame["date"] - first_day).dt.days.to_numpy()
    units = np.full((n_pairs, n_days), np.nan)
    units[row_pair, row_day] = frame["units"].to_numpy()
    prices = np.full((n_pairs, n_days), np.nan)
    prices[row_pair, row_day] = frame["sell_price"].to_numpy()
    observed = ~np.isnan(units)

    # store-wide gap days: after the store's first row, no row for any of its items
    stores = sorted(pairs["store_id"].unique())
    pair_store = pairs["store_id"].to_numpy()
    store_gap = np.zeros((n_pairs, n_days), dtype=bool)
    store_report: dict[str, Any] = {}
    over_allowance: dict[str, int] = {}
    for store in stores:
        members = pair_store == store
        has_data = observed[members].any(axis=0)
        closed = ~has_data
        closed[: int(np.flatnonzero(has_data)[0])] = False
        store_gap[members] = closed
        closed_days = [
            str((first_day + pd.Timedelta(days=int(d))).date()) for d in np.flatnonzero(closed)
        ]
        store_report[store] = {
            "store_gap_days": len(closed_days),
            "dates": closed_days[:REPORT_SAMPLE],
        }
        if len(closed_days) > limits.closure_day_allowance:
            over_allowance[store] = len(closed_days)
    if over_allowance:
        raise ImportRejectedError(
            f"store-wide gap days exceed the closure allowance of {limits.closure_day_allowance}"
            " per store; send the missing days or confirm the store was closed",
            {"stores": over_allowance, "closure_day_allowance": limits.closure_day_allowance},
        )

    day_index = np.arange(n_days)
    first_row = observed.argmax(axis=1)
    last_row = n_days - 1 - observed[:, ::-1].argmax(axis=1)
    prelaunch = day_index[None, :] < first_row[:, None]
    absent = ~observed & ~prelaunch & ~store_gap
    trailing = absent & (day_index[None, :] > last_row[:, None])
    inner = absent & ~trailing

    status = np.full((n_pairs, n_days), "observed", dtype=object)
    status[prelaunch] = "prelaunch"
    status[store_gap & ~prelaunch] = "store_gap"
    if missing_day_policy == "zero":
        status[absent] = "zero_filled"
        units[absent] = 0.0
        missing = store_gap & ~prelaunch
    else:
        status[inner] = "item_gap"
        status[trailing] = "trailing_gap"
        missing = (store_gap & ~prelaunch) | absent

    post_launch = (~prelaunch).sum(axis=1)
    series_missing = missing.sum(axis=1)
    share = series_missing / np.maximum(post_launch, 1)
    overall = float(series_missing.sum() / max(int(post_launch.sum()), 1))
    if overall > limits.max_missing_share:
        raise ImportRejectedError(
            f"{overall:.1%} of post-launch days are missing, above the limit of "
            f"{limits.max_missing_share:.0%}; send the missing days, or use "
            "missing_day_policy='zero' if absent rows mean no sales",
            {"missing_share": round(overall, 6), "max_missing_share": limits.max_missing_share},
        )
    keep = share <= limits.max_missing_share
    labels = [f"{s}:{i}" for s, i in pairs.itertuples(index=False)]
    too_sparse = [
        {"series": labels[k], "missing_share": round(float(share[k]), 4)}
        for k in np.flatnonzero(~keep)
    ]
    if not keep.any():
        raise ImportRejectedError(
            "every series is too sparse to forecast", {"too_sparse": too_sparse}
        )

    n_items = frame["item_id"].nunique()
    no_history = len(stores) * n_items - n_pairs
    counts = {
        name: int((status[keep] == name).sum())
        for name in (
            "observed",
            "zero_filled",
            "prelaunch",
            "store_gap",
            "item_gap",
            "trailing_gap",
        )
    }
    gap_report = {
        "rows_in_file": len(frame),
        "first_day": str(first_day.date()),
        "last_day": str((first_day + pd.Timedelta(days=n_days - 1)).date()),
        "n_days": n_days,
        "n_stores": len(stores),
        "n_items": int(n_items),
        "n_series_in_file": n_pairs,
        "n_series_kept": int(keep.sum()),
        "missing_day_policy": missing_day_policy,
        "day_status_counts": counts,
        "missing_share": round(overall, 6),
        "max_missing_share": limits.max_missing_share,
        "closure_day_allowance": limits.closure_day_allowance,
        "stores": store_report,
        "too_sparse": {"count": len(too_sparse), "series": too_sparse[:REPORT_SAMPLE]},
        "no_history": {
            "count": int(no_history),
            "note": "store x item pairs with no rows are not created and get no forecast",
        },
        "has_prices": bool(frame["sell_price"].notna().any()),
    }

    kept = np.flatnonzero(keep)
    attributes = frame.drop_duplicates(["store_id", "item_id"]).set_index(["store_id", "item_id"])
    prefix = dataset_id[:12]
    rows_per = n_days
    dates = pd.date_range(first_day, periods=n_days, freq="D")
    kept_pairs = pairs.iloc[kept].reset_index(drop=True)
    attrs = attributes.loc[list(kept_pairs.itertuples(index=False, name=None))]
    panel = pd.DataFrame(
        {
            "id": np.repeat(
                [f"{prefix}:{s}:{i}" for s, i in kept_pairs.itertuples(index=False)], rows_per
            ),
            "item_id": np.repeat(kept_pairs["item_id"].to_numpy(), rows_per),
            "dept_id": np.repeat(attrs["dept_id"].to_numpy(), rows_per),
            "cat_id": np.repeat(attrs["cat_id"].to_numpy(), rows_per),
            "store_id": np.repeat(kept_pairs["store_id"].to_numpy(), rows_per),
            "state_id": np.repeat(attrs["state_id"].to_numpy(), rows_per),
            "d_num": np.tile(np.arange(1, n_days + 1), len(kept)),
            "date": np.tile(dates.to_numpy(), len(kept)),
            "sales": units[kept].reshape(-1),
            "sell_price": prices[kept].reshape(-1),
            "snap": 0,
            "day_status": status[kept].reshape(-1),
        }
    )
    metadata = {
        "scope_note": (
            f"Client import: {int(keep.sum())} store x item series, {n_days} days "
            f"({gap_report['first_day']} to {gap_report['last_day']}), "
            f"missing_day_policy={missing_day_policy}."
        ),
        "missing_day_policy": missing_day_policy,
        "closure_day_allowance": limits.closure_day_allowance,
        "max_missing_share": limits.max_missing_share,
        "column_mapping": mapping,
        "gap_report": gap_report,
        "content_sha256": content_sha,
    }
    return SalesImport(
        dataset_id=dataset_id,
        panel=panel,
        gap_report=gap_report,
        column_mapping=mapping,
        policy=missing_day_policy,
        limits=limits,
        content_sha256=content_sha,
        metadata=metadata,
    )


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
    """Validate a stock CSV (store_id, item_id, on_hand[, on_order, as_of_day]).

    Every (store, item) must be a series of the target dataset; otherwise the file is refused
    so a typo cannot silently leave an item without stock.
    """
    mapping = _resolve_mapping(raw, column_mapping, STOCK_FIELDS, OPTIONAL_STOCK_FIELDS)
    frame = _read_csv(raw, mapping, max_rows)
    _check_ids(frame)
    frame["on_hand"] = _parse_non_negative(frame["on_hand"], "on_hand", integer=False)
    if "on_order" in frame:
        frame["on_order"] = _parse_non_negative(frame["on_order"], "on_order", integer=False)
    else:
        frame["on_order"] = 0.0
    if "as_of_day" in frame:
        frame["as_of_day"] = _parse_dates(frame["as_of_day"], "as_of_day").dt.date
    else:
        frame["as_of_day"] = default_day
    duplicated = frame.duplicated(["store_id", "item_id", "as_of_day"], keep=False)
    if duplicated.any():
        raise ImportRejectedError(
            "duplicate stock rows for the same store, item and day",
            {"rows": _bad_rows(duplicated)},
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
