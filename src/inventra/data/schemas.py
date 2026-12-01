"""Pandera schemas and structural checks for the M5 inputs and the prepared panel.

The 1,941 day columns of the sales file are not described column by column. Instead the header is
checked to be exactly the id columns followed by contiguous `d_1 .. d_N`, and each chunk gets one
vectorised non-null, integer and non-negative check (see `check_day_values`).
"""

import re
from collections.abc import Sequence

import numpy as np
import pandas as pd
import pandera.pandas as pa
from numpy.typing import NDArray

from inventra.data.errors import DataValidationError

SALES_ID_COLUMNS: tuple[str, ...] = (
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
)
CATEGORIES: tuple[str, ...] = ("FOODS", "HOBBIES", "HOUSEHOLD")
STATES: tuple[str, ...] = ("CA", "TX", "WI")
SNAP_COLUMNS: tuple[str, ...] = tuple(f"snap_{state}" for state in STATES)
EVENT_COLUMNS: tuple[str, ...] = ("event_name_1", "event_type_1", "event_name_2", "event_type_2")
CALENDAR_COLUMNS: tuple[str, ...] = (
    "date",
    "wm_yr_wk",
    "weekday",
    "wday",
    "month",
    "year",
    "d",
    *EVENT_COLUMNS,
    *SNAP_COLUMNS,
)
PRICE_COLUMNS: tuple[str, ...] = ("store_id", "item_id", "wm_yr_wk", "sell_price")
FLAG_COLUMNS: tuple[str, ...] = (
    "is_prelaunch",
    "is_unpriced",
    "is_probable_stockout",
    "is_unavailable",
)
INT16_MAX = int(np.iinfo(np.int16).max)

_DAY_COLUMN = re.compile(r"^d_\d+$")


def _consecutive_days(df: pd.DataFrame) -> bool:
    """Calendar dates and day numbers must both advance by exactly one per row."""
    dates_ok = bool((df["date"].diff().dropna() == pd.Timedelta(days=1)).all())
    days_ok = bool((df["d_num"].diff().dropna() == 1).all())
    return dates_ok and days_ok and int(df["d_num"].iloc[0]) == 1


CALENDAR_SCHEMA = pa.DataFrameSchema(
    {
        "date": pa.Column("datetime64[ns]", unique=True),
        "wm_yr_wk": pa.Column("int32", pa.Check.gt(0)),
        "weekday": pa.Column(nullable=False),
        "wday": pa.Column("int8", pa.Check.in_range(1, 7)),
        "month": pa.Column("int8", pa.Check.in_range(1, 12)),
        "year": pa.Column("int16", pa.Check.in_range(2000, 2100)),
        "d": pa.Column(None, pa.Check.str_matches(_DAY_COLUMN.pattern), unique=True),
        **{name: pa.Column(nullable=True) for name in EVENT_COLUMNS},
        **{name: pa.Column("int8", pa.Check.isin([0, 1])) for name in SNAP_COLUMNS},
        "d_num": pa.Column("int16", pa.Check.ge(1), unique=True),
    },
    checks=pa.Check(_consecutive_days, error="dates and day numbers must be consecutive"),
    strict=True,
    ordered=False,
)

SALES_ID_SCHEMA = pa.DataFrameSchema(
    {
        "id": pa.Column(nullable=False, unique=True),
        "item_id": pa.Column(nullable=False),
        "dept_id": pa.Column(nullable=False),
        "cat_id": pa.Column(None, pa.Check.isin(list(CATEGORIES))),
        "store_id": pa.Column(nullable=False),
        "state_id": pa.Column(None, pa.Check.isin(list(STATES))),
    },
    strict=False,
)

PRICES_SCHEMA = pa.DataFrameSchema(
    {
        "store_id": pa.Column("category"),
        "item_id": pa.Column("category"),
        "wm_yr_wk": pa.Column("int32", pa.Check.gt(0)),
        "sell_price": pa.Column("float32", pa.Check.gt(0)),
    },
    unique=["store_id", "item_id", "wm_yr_wk"],
    strict=True,
)

PANEL_BASE_SCHEMA = pa.DataFrameSchema(
    {
        **{name: pa.Column("category") for name in SALES_ID_COLUMNS},
        "d_num": pa.Column("int16", pa.Check.ge(1)),
        "date": pa.Column("datetime64[ns]"),
        "wm_yr_wk": pa.Column("int32"),
        "sales": pa.Column("int16", pa.Check.ge(0)),
        **{name: pa.Column("category", nullable=True) for name in EVENT_COLUMNS},
        "snap": pa.Column("int8", pa.Check.isin([0, 1])),
        "sell_price": pa.Column("float32", pa.Check.gt(0), nullable=True),
    },
    unique=["id", "date"],
    strict=True,
)

PANEL_SCHEMA = PANEL_BASE_SCHEMA.add_columns({name: pa.Column(bool) for name in FLAG_COLUMNS})


def validate_frame(schema: pa.DataFrameSchema, df: pd.DataFrame, file: str) -> pd.DataFrame:
    """Validate `df` against `schema`, converting pandera failures to `DataValidationError`."""
    try:
        return schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        cases = exc.failure_cases
        first = cases.iloc[0]
        column = first["column"]
        column_name = None if pd.isna(column) else str(column)
        examples = cases["failure_case"].dropna().astype(str).unique()[:3].tolist()
        problem = f"failed {first['check']} ({len(cases)} failure(s), e.g. {examples})"
        raise DataValidationError(file, column_name, problem) from exc


def check_header(found: Sequence[str], expected: Sequence[str], file: str) -> None:
    """Require the CSV header to be exactly `expected`, in order."""
    if list(found) == list(expected):
        return
    for position, name in enumerate(expected):
        if position >= len(found) or found[position] != name:
            got = found[position] if position < len(found) else "<end of header>"
            raise DataValidationError(file, name, f"expected at position {position}, got {got!r}")
    extra = list(found[len(expected) :])
    raise DataValidationError(file, extra[0], f"unexpected extra columns {extra[:3]}")


def check_sales_header(columns: Sequence[str], file: str) -> tuple[str, ...]:
    """Check the sales header is the id columns then contiguous `d_1 .. d_N`; return the days."""
    n_ids = len(SALES_ID_COLUMNS)
    check_header(columns[:n_ids], SALES_ID_COLUMNS, file)
    days = tuple(columns[n_ids:])
    if not days:
        raise DataValidationError(file, None, "no day columns after the id columns")
    for offset, name in enumerate(days, start=1):
        if name != f"d_{offset}":
            raise DataValidationError(
                file, name, f"day columns must be contiguous d_1..d_N; expected 'd_{offset}'"
            )
    return days


def check_day_values(values: NDArray[np.float32], day_columns: Sequence[str], file: str) -> None:
    """Vectorised check that every day value is present, integral, non-negative and fits int16."""
    problems: list[tuple[NDArray[np.bool_], str]] = [
        (np.isnan(values), "missing sales value"),
        (values < 0, "negative sales value"),
        (values > INT16_MAX, f"sales value above {INT16_MAX}"),
        (values != np.floor(values), "non-integer sales value"),
    ]
    for mask, problem in problems:
        bad_columns = np.flatnonzero(mask.any(axis=0))
        if bad_columns.size:
            raise DataValidationError(file, day_columns[int(bad_columns[0])], problem)
