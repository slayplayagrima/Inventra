"""Sales imports: daily rows or bill lines, validation, missing-day policy and gap reporting.

**Formats** (`format`):

- `daily`: one row per (store, item, date) that was recorded, with the units sold.
- `lines`: one row per bill line (store, item, quantity and a `date` or a `timestamp`), as
  billing tools export them. Lines are summed into daily totals per store and item.

**Returns.** Demand is the gross number of units sold. A return is not negative demand, so
returns never reduce `units`; they are kept separately as `returns_units`. In `lines`, a line
is a return when its quantity is negative or its `is_return` flag is set; in `daily`, returns
come from an optional `returns_units` column.

**Units.** An optional `unit` column gives each item's unit: piece (the default), kg, g, l or
ml; grams and millilitres are converted to kg and l. Quantities of items sold by the piece must
be whole numbers. An item must have one unit throughout the file.

**Dates and timezones.** Dates are read as YYYY-MM-DD unless `date_format` names another
supported format; ambiguous dates are never guessed. A `timestamp` is assigned to the store's
day: a timestamp without a UTC offset is the store's local time and needs `timezone` to be
given (it is not assumed); one with an offset is converted to `timezone` when given, and
otherwise taken in the offset it was written in (a UTC offset of zero then needs `timezone`,
because a UTC export does not say where the store is).

**Absent days.** Every absent day of every store x item pair that appears is classified:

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

A bill-line export never contains rows for items that did not sell, so for `lines` the `zero`
policy is usually right; a day without any bill at a store is still a store gap, not zero.

**Weekly closing days** (`closed_weekdays`, for example "SAT" or "SAT,SUN", declared by the
shop and never guessed): a store-wide day without rows that falls on a declared weekday is
`closed`. It is stored as missing and masked like a store gap, but it does not count towards
the closure allowance or the missing share. A declared weekday on which the store did sell is
an ordinary day. The preview suggests weekdays with no rows in at least 90% of their weeks.

**Stock adjustments** (`return_bill_prefix`, `lines` only, needs `bill_id`): when given, a
negative line is a return only if its bill starts with the prefix (or its `is_return` flag is
set); any other negative line is a stock adjustment (damage, write-off), left out of both
demand and returns and counted in the report. Without it, every negative line is a return. The
preview suggests a prefix when every fully negative bill starts with the same letters.

Store x item pairs that never appear are not created; their count is reported as "no history".
The missing share (missing days over post-launch days) is checked per series and overall: a
series above `max_missing_share` is excluded and listed as "too sparse"; an overall share above
it rejects the import. The densified panel (pairs x days) is capped at `max_panel_rows`.

The dataset id is a SHA-256 over the normalised daily content plus the column mapping, the
policy and the thresholds, so the same data imported under different rules is a different
dataset. For whole-unit data without returns, the normalised content is exactly as in the first
import version, so existing dataset ids stay valid.
"""

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd

from inventra.ingest import mapping as columns
from inventra.ingest.common import (
    DATE_FORMATS,
    REPORT_SAMPLE,
    ImportLimits,
    ImportRejectedError,
    bad_rows,
    check_ids,
    parse_dates,
    parse_non_negative,
    sample,
)
from inventra.ingest.readers import MAX_UNCOMPRESSED_BYTES, read_table

MissingDayPolicy = Literal["zero", "missing"]
SalesFormat = Literal["daily", "lines"]
IMPORT_VERSION = 1
PREVIEW_ROWS = 20
UNITS: dict[str, tuple[str, float]] = {
    **dict.fromkeys(
        ("", "piece", "pieces", "pc", "pcs", "each", "ea", "nos", "no", "unit", "units"),
        ("piece", 1.0),
    ),
    **dict.fromkeys(("kg", "kgs", "kilo", "kilos", "kilogram", "kilograms"), ("kg", 1.0)),
    **dict.fromkeys(("g", "gm", "gms", "gram", "grams"), ("kg", 0.001)),
    **dict.fromkeys(("l", "ltr", "ltrs", "litre", "litres", "liter", "liters"), ("l", 1.0)),
    **dict.fromkeys(("ml", "millilitre", "millilitres", "milliliter", "milliliters"), ("l", 0.001)),
}
RETURN_TRUE = frozenset({"1", "true", "yes", "y", "return", "returned", "r", "refund"})
RETURN_FALSE = frozenset({"", "0", "false", "no", "n", "sale", "sold", "s"})
_OFFSET = r"(Z|[+-]\d{2}:?\d{2})$"
WEEKDAYS = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")
CLOSED_SUGGESTION_SHARE = 0.9
CLOSED_SUGGESTION_MIN_WEEKS = 4
_PREFIX = re.compile(r"^[^0-9]*")
_ZONE_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_+-]*(/[A-Za-z0-9_+-]+)*$")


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


def zone(name: str | None) -> ZoneInfo | None:
    """The IANA timezone `name` (None when not given)."""
    if name is None or name.strip() == "":
        return None
    name = name.strip()
    if not _ZONE_NAME.match(name):
        raise ImportRejectedError("timezone must be an IANA name such as Asia/Kolkata")
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError) as exc:
        raise ImportRejectedError(
            "timezone must be an IANA name such as Asia/Kolkata", {"timezone": name}
        ) from exc


def closed_weekdays_parse(value: str | None) -> tuple[int, ...]:
    """Weekday numbers (Monday = 0) from a list such as "SAT,SUN" (empty when not given)."""
    if value is None or value.strip() == "":
        return ()
    full = ("MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY")
    days: set[int] = set()
    for part in re.split(r"[\s,;]+", value.strip().upper()):
        if part in WEEKDAYS:
            days.add(WEEKDAYS.index(part))
        elif part in full:
            days.add(full.index(part))
        elif part:
            raise ImportRejectedError(
                "closed_weekdays must list weekdays such as SAT or SAT,SUN",
                {"value": value[:100]},
            )
    if len(days) == len(WEEKDAYS):
        raise ImportRejectedError("closed_weekdays cannot close every day of the week")
    return tuple(sorted(days))


def _bill_prefix(value: str | None, fmt: str, mapped: dict[str, str]) -> str | None:
    if value is None or value.strip() == "":
        return None
    if fmt != "lines":
        raise ImportRejectedError("return_bill_prefix applies to format='lines' only")
    if "bill_id" not in mapped:
        raise ImportRejectedError("return_bill_prefix needs a bill_id column (map one)")
    prefix = value.strip()
    if len(prefix) > 20:
        raise ImportRejectedError("return_bill_prefix must be at most 20 characters")
    return prefix


def _fields(fmt: SalesFormat) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    if fmt == "daily":
        return columns.DAILY_REQUIRED, columns.DAILY_OPTIONAL, ()
    return columns.LINES_REQUIRED, columns.LINES_OPTIONAL, columns.LINES_DAY_FIELDS


def _check_options(fmt: str, date_format: str | None) -> None:
    if fmt not in ("daily", "lines"):
        raise ImportRejectedError("format must be 'daily' or 'lines'")
    if date_format is not None and date_format not in DATE_FORMATS:
        raise ImportRejectedError("unsupported date_format", {"supported": list(DATE_FORMATS)})


def _units(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(normalised unit, factor to that unit) per row; every item must have one unit."""
    if "unit" not in frame:
        return (
            pd.Series("piece", index=frame.index, dtype=object),
            pd.Series(1.0, index=frame.index),
        )
    key = frame["unit"].str.strip().str.lower().str.replace(".", "", regex=False)
    known = key.map(UNITS.get)
    bad = known.isna()
    if bad.any():
        raise ImportRejectedError(
            "unit must be one of piece, kg, g, l or ml", {"rows": bad_rows(bad)}
        )
    unit = known.map(lambda pair: pair[0])
    factor = known.map(lambda pair: pair[1]).astype("float64")
    mixed = unit.groupby(frame["item_id"]).nunique() > 1
    if mixed.any():
        raise ImportRejectedError(
            "an item has more than one unit", {"items": sample(mixed[mixed].index)}
        )
    return unit, factor


def _quantity(values: pd.Series, name: str, piece: pd.Series, *, signed: bool) -> pd.Series:
    """Numbers (negative only when `signed`); whole numbers for items sold by the piece."""
    parsed = pd.to_numeric(values.str.strip(), errors="coerce")
    bad = parsed.isna() | ~np.isfinite(parsed)
    if not signed:
        bad |= parsed < 0
    bad |= piece.to_numpy() & (parsed.fillna(0) % 1 != 0)
    if bad.any():
        sign = "" if signed else " >= 0"
        kind = (
            "a whole number"
            if bool(piece.all())
            else "a number (a whole number for items sold by the piece)"
        )
        raise ImportRejectedError(f"{name} must be {kind}{sign}", {"rows": bad_rows(bad)})
    return parsed.astype("float64")


def _prices(frame: pd.DataFrame) -> pd.Series:
    if "sell_price" not in frame:
        return pd.Series(np.nan, index=frame.index)
    blank = frame["sell_price"].str.strip() == ""
    price = frame["sell_price"].where(~blank, "0")
    return parse_non_negative(price, "sell_price", integer=False).where(~blank, np.nan)


def _return_flags(values: pd.Series) -> pd.Series:
    key = values.str.strip().str.lower()
    bad = ~key.isin(RETURN_TRUE | RETURN_FALSE)
    if bad.any():
        raise ImportRejectedError(
            "is_return must be yes/no, true/false, 1/0, return/sale or empty",
            {"rows": bad_rows(bad)},
        )
    return key.isin(RETURN_TRUE)


def _timestamp_days(
    values: pd.Series, date_format: str | None, tz: ZoneInfo | None
) -> tuple[pd.Series, dict[str, Any]]:
    """The store's calendar day of each timestamp (see the module docstring)."""
    clean = values.str.strip()
    offset = clean.str.extract(_OFFSET, expand=False)
    local_text = clean.str.replace(_OFFSET, "", regex=True).str.strip()
    local = pd.to_datetime(local_text, format="ISO8601", errors="coerce")
    if date_format is not None and date_format != "YYYY-MM-DD":
        base = DATE_FORMATS[date_format]
        for pattern in (f"{base} %H:%M:%S", f"{base} %H:%M", base):
            local = local.fillna(pd.to_datetime(local_text, format=pattern, errors="coerce"))
    bad = local.isna()
    if bad.any():
        expected = (
            "YYYY-MM-DD HH:MM[:SS]"
            if date_format in (None, "YYYY-MM-DD")
            else (f"{date_format} HH:MM[:SS] or YYYY-MM-DD HH:MM[:SS]")
        )
        raise ImportRejectedError(
            f"timestamp must be a date and time in {expected} format, optionally with a UTC "
            "offset such as +05:30 or Z",
            {"rows": bad_rows(bad)},
        )
    has_offset = offset.notna()
    if tz is None:
        naive = ~has_offset
        if naive.any():
            raise ImportRejectedError(
                "timestamps without a UTC offset need timezone (for example Asia/Kolkata); "
                "the store's timezone is not assumed",
                {"rows": bad_rows(naive)},
            )
        utc = has_offset & offset.isin(["Z", "+00:00", "-00:00", "+0000", "-0000"])
        if utc.any():
            raise ImportRejectedError(
                "UTC timestamps need timezone (for example Asia/Kolkata) to find the store's day",
                {"rows": bad_rows(utc)},
            )
    days = local.dt.normalize()
    if has_offset.any() and tz is not None:
        text = offset[has_offset].replace("Z", "+00:00")
        sign = np.where(text.str[0] == "-", -1, 1)
        digits = text.str.replace(":", "", regex=False)
        minutes = sign * (digits.str[1:3].astype(int) * 60 + digits.str[3:5].astype(int))
        utc_time = local[has_offset] - pd.to_timedelta(minutes, unit="m")
        converted = utc_time.dt.tz_localize("UTC").dt.tz_convert(tz.key).dt.tz_localize(None)
        days[has_offset] = converted.dt.normalize()
    info = {
        "timestamps": len(values),
        "with_utc_offset": int(has_offset.sum()),
        "timezone": None if tz is None else tz.key,
        "rule": (
            "local timestamps are taken as store time; timestamps with an offset are converted "
            "to the store timezone"
            if tz is not None
            else "timestamps are taken in the UTC offset they were written in"
        ),
    }
    return days, info


def _parse(
    frame: pd.DataFrame,
    fmt: SalesFormat,
    date_format: str | None,
    tz: ZoneInfo | None,
    return_bill_prefix: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validated rows (daily) or lines with gross units, returns, price and unit."""
    check_ids(frame)
    info: dict[str, Any] = {}
    unit, factor = _units(frame)
    piece = unit == "piece"
    if fmt == "daily":
        frame["date"] = parse_dates(frame["date"], "date", date_format)
        if "unit" in frame:
            units = _quantity(frame["units"], "units", piece, signed=False)
        else:
            units = parse_non_negative(frame["units"], "units", integer=True)
        frame["units"] = units
        if "returns_units" in frame:
            blank = frame["returns_units"].str.strip() == ""
            returned = frame["returns_units"].where(~blank, "0")
            frame["returns_units"] = _quantity(returned, "returns_units", piece, signed=False)
    else:
        if "timestamp" in frame:
            frame["date"], info["day_assignment"] = _timestamp_days(
                frame["timestamp"], date_format, tz
            )
        else:
            frame["date"] = parse_dates(frame["date"], "date", date_format)
            info["day_assignment"] = {"rule": "the date column is the store's day"}
        quantity = _quantity(frame["units"], "units", piece, signed=True)
        flagged = (
            _return_flags(frame["is_return"])
            if "is_return" in frame
            else pd.Series(False, index=frame.index)
        )
        negative = quantity < 0
        adjustment = pd.Series(False, index=frame.index)
        if return_bill_prefix is not None:
            on_return_bill = frame["bill_id"].str.strip().str.startswith(return_bill_prefix)
            adjustment = negative & ~on_return_bill & ~flagged
        is_return = (negative | flagged) & ~adjustment
        magnitude = quantity.abs()
        info["lines"] = {
            "n_lines": len(frame),
            "n_return_lines": int(is_return.sum()),
        }
        if return_bill_prefix is not None:
            info["lines"]["return_bill_prefix"] = return_bill_prefix
            info["lines"]["n_adjustment_lines"] = int(adjustment.sum())
            info["lines"]["adjustment_units"] = round(
                float((magnitude * factor)[adjustment].sum()), 6
            )
            info["lines"]["adjustment_note"] = (
                "negative lines on bills without the return prefix are stock adjustments; "
                "they are neither demand nor returns"
            )
        if "bill_id" in frame:
            info["lines"]["n_bills"] = int(frame["bill_id"].str.strip().nunique())
        frame["units"] = magnitude.where(~is_return, 0.0)
        frame["returns_units"] = magnitude.where(is_return, 0.0)
        if adjustment.any():
            keep_lines = ~adjustment.to_numpy()
            frame = frame[keep_lines]
            factor = factor[keep_lines]
            unit = unit[keep_lines]
    frame["sell_price"] = _prices(frame)
    for name in ("units", "returns_units"):
        if name in frame:
            frame[name] = (frame[name] * factor).round(6)
    frame["unit"] = unit
    for name, default in (("dept_id", "unknown"), ("cat_id", "unknown"), ("state_id", "-")):
        if name not in frame:
            frame[name] = default
    return frame, info


def _aggregate(lines: pd.DataFrame) -> pd.DataFrame:
    """Daily totals per store and item: gross units, returns and a units-weighted price."""
    priced = lines["sell_price"].notna() & (lines["units"] > 0)
    lines = lines.assign(
        _value=(lines["sell_price"] * lines["units"]).where(priced, 0.0),
        _priced_units=lines["units"].where(priced, 0.0),
    )
    keys = ["store_id", "item_id", "date"]
    daily = lines.groupby(keys, sort=True).agg(
        units=("units", "sum"),
        returns_units=("returns_units", "sum"),
        _value=("_value", "sum"),
        _priced_units=("_priced_units", "sum"),
        dept_id=("dept_id", "first"),
        cat_id=("cat_id", "first"),
        state_id=("state_id", "first"),
        unit=("unit", "first"),
    )
    daily["sell_price"] = (daily["_value"] / daily["_priced_units"]).where(
        daily["_priced_units"] > 0, np.nan
    )
    daily["units"] = daily["units"].round(6)
    daily["returns_units"] = daily["returns_units"].round(6)
    return daily.drop(columns=["_value", "_priced_units"]).reset_index()


def _check_attributes(frame: pd.DataFrame) -> None:
    conflicting = frame.groupby("item_id")[["dept_id", "cat_id"]].nunique().max(axis=1) > 1
    if conflicting.any():
        raise ImportRejectedError(
            "an item has more than one dept_id or cat_id",
            {"items": sample(conflicting[conflicting].index)},
        )


def _content_hash(
    rows: pd.DataFrame,
    mapping: dict[str, str],
    policy: str,
    limits: ImportLimits,
    *,
    has_returns: bool,
    whole_units: bool,
    extra_rules: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """(content SHA-256, dataset id) over normalised rows, mapping, policy and thresholds.

    Returns and units join the content only when present (any returns, any non-piece unit),
    so whole-unit data without returns hashes exactly as in import version 1.
    """
    names = [
        "store_id",
        "item_id",
        "date",
        "units",
        "sell_price",
        "dept_id",
        "cat_id",
        "state_id",
    ]
    if has_returns:
        names.append("returns_units")
    if not whole_units:
        names.append("unit")
    normal = rows[names].copy()
    normal["date"] = normal["date"].dt.strftime("%Y-%m-%d")
    if whole_units:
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
        **(extra_rules or {}),
    }
    return content, hashlib.sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest()


def import_sales(
    raw: bytes,
    *,
    missing_day_policy: MissingDayPolicy,
    column_mapping: dict[str, str] | None = None,
    limits: ImportLimits | None = None,
    format: SalesFormat = "daily",
    sheet: str | None = None,
    date_format: str | None = None,
    timezone: str | None = None,
    closed_weekdays: str | None = None,
    return_bill_prefix: str | None = None,
    item_aliases: dict[str, str] | None = None,
    max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES,
) -> SalesImport:
    """Validate a sales file (CSV or .xlsx) and build a dense panel with explicit day statuses.

    `item_aliases` (old code -> catalog item) rewrites item codes before anything else, so a
    renamed or merged SKU keeps its history. Only the aliases that matched a row join the
    dataset id, so storing unrelated aliases never changes it.
    """
    if missing_day_policy not in ("zero", "missing"):
        raise ImportRejectedError("missing_day_policy must be 'zero' or 'missing'")
    _check_options(format, date_format)
    tz = zone(timezone)
    closed = closed_weekdays_parse(closed_weekdays)
    limits = limits or ImportLimits()
    head = read_table(raw, sheet=sheet, nrows=0, max_uncompressed_bytes=max_uncompressed_bytes)
    required, optional, one_of = _fields(format)
    mapping = columns.resolve(head.header, column_mapping, required, optional, one_of)
    prefix = _bill_prefix(return_bill_prefix, format, mapping)
    wanted = set(mapping.values())
    table = read_table(
        raw,
        sheet=sheet,
        usecols=lambda name: name in wanted,
        nrows=limits.max_import_rows + 1,
        max_uncompressed_bytes=max_uncompressed_bytes,
    )
    frame = table.frame
    missing = sorted(source for source in wanted if source not in frame.columns)
    if missing:
        raise ImportRejectedError("columns not found in the file", {"missing_columns": missing})
    if len(frame) > limits.max_import_rows:
        raise ImportRejectedError(
            f"file has more than {limits.max_import_rows:,} rows",
            {"max_rows": limits.max_import_rows},
        )
    if frame.empty:
        raise ImportRejectedError("file has no data rows")
    frame = frame.rename(columns={source: name for name, source in mapping.items()})
    rows_in_file = len(frame)
    applied: dict[str, str] = {}
    alias_info: dict[str, Any] | None = None
    if item_aliases is not None:
        codes = frame["item_id"].str.strip()
        hit = codes.isin(set(item_aliases))
        applied = {c: item_aliases[c] for c in sorted(set(codes[hit]))}
        frame["item_id"] = codes.where(~hit, codes.map(applied))
        alias_info = {
            "rows_rewritten": int(hit.sum()),
            "aliases_applied": dict(list(applied.items())[:REPORT_SAMPLE]),
            "n_aliases_applied": len(applied),
        }
    frame, parse_info = _parse(frame, format, date_format, tz, prefix)
    if alias_info is not None:
        parse_info["item_aliases"] = alias_info
    if frame.empty:
        raise ImportRejectedError("file has no sales or return lines (only stock adjustments)")
    if format == "lines":
        _check_attributes(frame)
        frame = _aggregate(frame)
    else:
        duplicated = frame.duplicated(["store_id", "item_id", "date"], keep=False)
        if duplicated.any():
            message = "duplicate rows for the same store, item and date"
            if applied:
                message += " (after applying item aliases: an old and a new code on one day)"
            raise ImportRejectedError(message, {"rows": bad_rows(duplicated)})
        _check_attributes(frame)
    options: dict[str, Any] = {
        "format": format,
        "date_format": date_format,
        "timezone": timezone,
        **table.info,
    }
    extra: dict[str, Any] = {}
    if closed:
        options["closed_weekdays"] = [WEEKDAYS[d] for d in closed]
        extra["closed_weekdays"] = options["closed_weekdays"]
    if prefix is not None:
        options["return_bill_prefix"] = prefix
        extra["return_bill_prefix"] = prefix
    if item_aliases is not None:
        options["apply_item_aliases"] = True
    if applied:
        extra["item_aliases"] = applied
    return _build(
        frame, mapping, missing_day_policy, limits, rows_in_file, parse_info, options, closed, extra
    )


def _build(
    frame: pd.DataFrame,
    mapping: dict[str, str],
    missing_day_policy: MissingDayPolicy,
    limits: ImportLimits,
    rows_in_file: int,
    parse_info: dict[str, Any],
    options: dict[str, Any],
    closed_days_of_week: tuple[int, ...] = (),
    extra_rules: dict[str, Any] | None = None,
) -> SalesImport:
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

    has_returns = "returns_units" in frame and bool((frame["returns_units"] > 0).any())
    whole_units = bool((frame["unit"] == "piece").all())
    content_sha, dataset_id = _content_hash(
        frame,
        mapping,
        missing_day_policy,
        limits,
        has_returns=has_returns,
        whole_units=whole_units,
        extra_rules=extra_rules,
    )
    pair_index = {(s, i): k for k, (s, i) in enumerate(pairs.itertuples(index=False))}
    row_pair = np.array(
        [pair_index[(s, i)] for s, i in zip(frame["store_id"], frame["item_id"], strict=True)]
    )
    row_day = (frame["date"] - first_day).dt.days.to_numpy()
    units = np.full((n_pairs, n_days), np.nan)
    units[row_pair, row_day] = frame["units"].to_numpy()
    prices = np.full((n_pairs, n_days), np.nan)
    prices[row_pair, row_day] = frame["sell_price"].to_numpy()
    returns = None
    if has_returns:
        returns = np.full((n_pairs, n_days), np.nan)
        returns[row_pair, row_day] = frame["returns_units"].to_numpy()
    observed = ~np.isnan(units)

    # store-wide gap days: after the store's first row, no row for any of its items; those on a
    # declared closing weekday are `closed` instead
    stores = sorted(pairs["store_id"].unique())
    pair_store = pairs["store_id"].to_numpy()
    weekday = (first_day.day_of_week + np.arange(n_days)) % 7
    on_closing_day = np.isin(weekday, closed_days_of_week)
    store_gap = np.zeros((n_pairs, n_days), dtype=bool)
    store_closed = np.zeros((n_pairs, n_days), dtype=bool)
    store_report: dict[str, Any] = {}
    over_allowance: dict[str, int] = {}
    for store in stores:
        members = pair_store == store
        has_data = observed[members].any(axis=0)
        empty = ~has_data
        empty[: int(np.flatnonzero(has_data)[0])] = False
        store_closed[members] = empty & on_closing_day
        gap = empty & ~on_closing_day
        store_gap[members] = gap
        closed_days = [
            str((first_day + pd.Timedelta(days=int(d))).date()) for d in np.flatnonzero(gap)
        ]
        store_report[store] = {
            "store_gap_days": len(closed_days),
            "dates": closed_days[:REPORT_SAMPLE],
        }
        if closed_days_of_week:
            store_report[store]["closed_days"] = int((empty & on_closing_day).sum())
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
    closed = store_closed & ~prelaunch
    absent = ~observed & ~prelaunch & ~store_gap & ~closed
    trailing = absent & (day_index[None, :] > last_row[:, None])
    inner = absent & ~trailing

    status = np.full((n_pairs, n_days), "observed", dtype=object)
    status[prelaunch] = "prelaunch"
    status[store_gap & ~prelaunch] = "store_gap"
    status[closed] = "closed"
    if missing_day_policy == "zero":
        status[absent] = "zero_filled"
        units[absent] = 0.0
        missing = store_gap & ~prelaunch
    else:
        status[inner] = "item_gap"
        status[trailing] = "trailing_gap"
        missing = (store_gap & ~prelaunch) | absent

    post_launch = (~prelaunch & ~closed).sum(axis=1)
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
    if closed_days_of_week:
        counts["closed"] = int((status[keep] == "closed").sum())
    item_units = frame.drop_duplicates("item_id")["unit"].value_counts()
    gap_report: dict[str, Any] = {
        "rows_in_file": rows_in_file,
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
        "format": options["format"],
        "file": {k: v for k, v in options.items() if k not in ("format",)},
        "items_by_unit": {str(k): int(v) for k, v in item_units.items()},
        "returns": {
            "days_with_returns": (
                int((frame["returns_units"] > 0).sum()) if "returns_units" in frame else 0
            ),
            "units_returned": (
                round(float(frame["returns_units"].sum()), 6) if "returns_units" in frame else 0.0
            ),
            "note": "demand is gross units sold; returns are kept separately and never subtracted",
        },
        **parse_info,
    }
    if closed_days_of_week:
        gap_report["closed_weekdays"] = [WEEKDAYS[d] for d in closed_days_of_week]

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
    panel["unit"] = pd.Categorical(np.repeat(attrs["unit"].to_numpy(), rows_per))
    if returns is not None:
        panel["returns_units"] = returns[kept].reshape(-1)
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
        "import_format": options["format"],
        "import_options": options,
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


def _error(exc: ImportRejectedError) -> dict[str, Any]:
    return {"message": str(exc), "details": exc.details}


def _date_candidates(values: pd.Series) -> list[str]:
    text = values.str.strip()
    text = text[text != ""].str.replace(_OFFSET, "", regex=True).str.split(r"[T ]", n=1).str[0]
    if text.empty:
        return []
    return [
        name
        for name, pattern in DATE_FORMATS.items()
        if pd.to_datetime(text, format=pattern, errors="coerce").notna().all()
    ]


def _suggest_closed_weekdays(rows: pd.DataFrame) -> dict[str, Any]:
    """Weekdays without rows in at least 90% of their weeks, in every store of the file."""
    per_store: dict[str, list[str]] = {}
    for store, part in rows.groupby("store_id", sort=True):
        days = pd.DatetimeIndex(part["date"].dt.normalize().unique())
        span = pd.date_range(days.min(), days.max(), freq="D")
        names = []
        for number, name in enumerate(WEEKDAYS):
            weeks = int((span.day_of_week == number).sum())
            if weeks < CLOSED_SUGGESTION_MIN_WEEKS:
                continue
            open_days = int((days.day_of_week == number).sum())
            if (weeks - open_days) / weeks >= CLOSED_SUGGESTION_SHARE:
                names.append(name)
        per_store[str(store)] = names
    common = [n for n in WEEKDAYS if per_store and all(n in v for v in per_store.values())]
    return {"suggested": common, "by_store": dict(list(per_store.items())[:REPORT_SAMPLE])}


def _suggest_bill_prefix(frame: pd.DataFrame) -> str | None:
    """The shared leading letters of every fully negative bill, if they all share them."""
    if "bill_id" not in frame or "units" not in frame:
        return None
    quantity = pd.to_numeric(frame["units"].str.strip(), errors="coerce")
    bills = frame["bill_id"].str.strip()
    negative = quantity.lt(0).groupby(bills).all()
    fully_negative = negative[negative].index
    if len(fully_negative) == 0:
        return None
    prefixes = {_PREFIX.match(str(bill)).group(0) for bill in fully_negative}  # type: ignore[union-attr]
    if len(prefixes) != 1:
        return None
    prefix = prefixes.pop()
    return prefix if prefix.strip() != "" else None


def preview_sales(
    raw: bytes,
    *,
    format: SalesFormat = "daily",
    sheet: str | None = None,
    date_format: str | None = None,
    timezone: str | None = None,
    return_bill_prefix: str | None = None,
    column_mapping: dict[str, str] | None = None,
    n_rows: int = PREVIEW_ROWS,
    max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES,
) -> dict[str, Any]:
    """Read the first rows and report how they would be imported. Nothing is stored.

    Errors are collected rather than raised. The suggested mapping comes from common export
    header names; send it back as `column_mapping` to use it. `suggested_closed_weekdays` and
    `suggested_return_bill_prefix` are read from the whole file and are only suggestions: they
    apply only when sent back as `closed_weekdays` and `return_bill_prefix`.
    """
    out: dict[str, Any] = {
        "saved": False,
        "note": "preview of the first rows only; nothing was saved, and the whole file is "
        "validated on import",
        "format": format,
        "file": None,
        "header": [],
        "suggested_mapping": {},
        "mapping_used": None,
        "date_format_candidates": [],
        "suggested_closed_weekdays": [],
        "closed_weekdays_by_store": {},
        "suggested_return_bill_prefix": None,
        "sample": [],
        "errors": [],
    }
    try:
        _check_options(format, date_format)
        tz = zone(timezone)
        table = read_table(
            raw, sheet=sheet, nrows=n_rows, max_uncompressed_bytes=max_uncompressed_bytes
        )
    except ImportRejectedError as exc:
        out["errors"].append(_error(exc))
        return out
    out["file"] = table.info
    out["header"] = table.header
    required, optional, one_of = _fields(format)
    suggested = columns.suggest(table.header, (*required, *one_of, *optional))
    if "date" in suggested and "timestamp" in suggested:
        suggested.pop("timestamp")
    out["suggested_mapping"] = suggested
    try:
        mapping = columns.resolve(
            table.header,
            column_mapping if column_mapping is not None else suggested,
            required,
            optional,
            one_of,
        )
        out["mapping_used"] = mapping
        missing = sorted(c for c in set(mapping.values()) if c not in table.frame.columns)
        if missing:
            raise ImportRejectedError("columns not found in the file", {"missing_columns": missing})
        frame = table.frame[list(mapping.values())].rename(
            columns={source: name for name, source in mapping.items()}
        )
        day_field = "timestamp" if "timestamp" in frame else "date"
        out["date_format_candidates"] = _date_candidates(frame[day_field])
        if frame.empty:
            raise ImportRejectedError("file has no data rows")
        prefix = _bill_prefix(return_bill_prefix, format, mapping)
        rows, info = _parse(frame.copy(), format, date_format, tz, prefix)
        out.update(info)
        shown = ["date", "store_id", "item_id", "units", "returns_units", "unit", "sell_price"]
        view = rows[[c for c in shown if c in rows]].copy()
        view["date"] = view["date"].dt.strftime("%Y-%m-%d")
        view = view.astype(object).where(view.notna(), None)
        out["sample"] = view.to_dict(orient="records")
        _whole_file_suggestions(out, raw, sheet, mapping, format, date_format, tz, prefix)
    except ImportRejectedError as exc:
        out["errors"].append(_error(exc))
    return out


def _whole_file_suggestions(
    out: dict[str, Any],
    raw: bytes,
    sheet: str | None,
    mapping: dict[str, str],
    fmt: SalesFormat,
    date_format: str | None,
    tz: ZoneInfo | None,
    prefix: str | None,
) -> None:
    """Fill the closed-weekday and return-prefix suggestions from every row of the file."""
    wanted = set(mapping.values())
    whole = read_table(
        raw,
        sheet=sheet,
        usecols=lambda name: name in wanted,
        nrows=ImportLimits().max_import_rows,
    ).frame
    whole = whole.rename(columns={source: name for name, source in mapping.items()})
    if fmt == "lines":
        out["suggested_return_bill_prefix"] = _suggest_bill_prefix(whole)
    try:
        rows, _ = _parse(whole.copy(), fmt, date_format, tz, prefix)
    except ImportRejectedError:
        return  # the sample's errors already say what to fix
    if not rows.empty:
        closed = _suggest_closed_weekdays(rows)
        out["suggested_closed_weekdays"] = closed["suggested"]
        out["closed_weekdays_by_store"] = closed["by_store"]
