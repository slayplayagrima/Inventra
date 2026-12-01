"""Memory-safe readers for the raw M5 CSV files.

The sales and price files are never read into a single DataFrame. Sales are streamed in row
chunks with day columns downcast to int16, and prices are streamed and filtered to the
(store, item) pairs that are actually needed. Every reader validates what it returns and raises
`DataValidationError` naming the file, the column and the problem.
"""

import csv
import hashlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from inventra.data.errors import DataValidationError
from inventra.data.schemas import (
    CALENDAR_COLUMNS,
    CALENDAR_SCHEMA,
    EVENT_COLUMNS,
    PRICE_COLUMNS,
    PRICES_SCHEMA,
    SALES_ID_COLUMNS,
    SALES_ID_SCHEMA,
    SNAP_COLUMNS,
    check_day_values,
    check_header,
    check_sales_header,
    validate_frame,
)

_HASH_BLOCK = 1024 * 1024


@dataclass(frozen=True)
class SalesHeader:
    """Parsed header of a sales file."""

    id_columns: tuple[str, ...]
    day_columns: tuple[str, ...]

    @property
    def n_days(self) -> int:
        """Number of daily sales columns (`d_1 .. d_N`)."""
        return len(self.day_columns)


def file_sha256(path: Path) -> str:
    """Return the hex SHA-256 of a file, streamed in 1 MB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(_HASH_BLOCK):
            digest.update(block)
    return digest.hexdigest()


def _read_header(path: Path) -> list[str]:
    with path.open(newline="") as handle:
        row = next(csv.reader(handle), None)
    if row is None:
        raise DataValidationError(path.name, None, "file is empty")
    return row


def _cast(df: pd.DataFrame, column: str, dtype: str, file: str) -> None:
    """Cast one column in place, reporting bad values as `DataValidationError`."""
    try:
        df[column] = df[column].astype(np.dtype(dtype))
    except (TypeError, ValueError, OverflowError) as exc:
        raise DataValidationError(file, column, f"cannot convert to {dtype}: {exc}") from exc


def read_calendar(path: Path) -> pd.DataFrame:
    """Read and validate `calendar.csv`; adds a parsed `date` and an int16 `d_num`."""
    file = path.name
    check_header(_read_header(path), CALENDAR_COLUMNS, file)
    calendar = pd.read_csv(path, dtype={name: "str" for name in (*EVENT_COLUMNS, "d")})
    try:
        calendar["date"] = pd.to_datetime(calendar["date"], format="%Y-%m-%d").astype(
            "datetime64[ns]"
        )
    except (TypeError, ValueError) as exc:
        raise DataValidationError(file, "date", f"expected YYYY-MM-DD dates: {exc}") from exc
    for column, dtype in (("wm_yr_wk", "int32"), ("wday", "int8"), ("month", "int8")):
        _cast(calendar, column, dtype, file)
    _cast(calendar, "year", "int16", file)
    for column in SNAP_COLUMNS:
        _cast(calendar, column, "int8", file)
    day_numbers = calendar["d"].str.extract(r"^d_(\d+)$", expand=False)
    if day_numbers.isna().any():
        bad = calendar.loc[day_numbers.isna(), "d"].iloc[0]
        raise DataValidationError(file, "d", f"expected values like 'd_1', got {bad!r}")
    calendar["d_num"] = day_numbers.astype("int16")
    return validate_frame(CALENDAR_SCHEMA, calendar, file)


def read_sales_header(path: Path) -> SalesHeader:
    """Read and check the sales header: the id columns, then contiguous `d_1 .. d_N`."""
    columns = _read_header(path)
    days = check_sales_header(columns, path.name)
    return SalesHeader(id_columns=SALES_ID_COLUMNS, day_columns=days)


def iter_sales_chunks(
    path: Path, chunk_rows: int, stores: Iterable[str] | None = None
) -> Iterator[pd.DataFrame]:
    """Stream the sales file in validated chunks, optionally keeping only some stores.

    Id columns are categorical and day columns int16. Every chunk is validated before the store
    filter is applied, so a bad row anywhere in the file fails the run. Ids must be unique across
    the whole file, not just within a chunk.
    """
    file = path.name
    header = read_sales_header(path)
    keep = None if stores is None else set(stores)
    dtypes: dict[str, str] = {name: "str" for name in header.id_columns}
    dtypes.update({name: "float32" for name in header.day_columns})
    seen_ids: set[str] = set()
    try:
        reader = pd.read_csv(path, dtype=dtypes, chunksize=chunk_rows)
        with reader:
            for raw in reader:
                chunk: pd.DataFrame = raw
                yield _prepare_sales_chunk(chunk, header, file, seen_ids, keep)
    except ValueError as exc:
        if isinstance(exc, DataValidationError):
            raise
        raise DataValidationError(file, None, f"unreadable values: {exc}") from exc


def _prepare_sales_chunk(
    chunk: pd.DataFrame,
    header: SalesHeader,
    file: str,
    seen_ids: set[str],
    keep: set[str] | None,
) -> pd.DataFrame:
    ids = validate_frame(SALES_ID_SCHEMA, chunk[list(header.id_columns)], file)
    repeated = seen_ids.intersection(ids["id"])
    if repeated:
        raise DataValidationError(
            file, "id", f"duplicate ids across chunks, e.g. {min(repeated)!r}"
        )
    seen_ids.update(ids["id"])
    values = chunk[list(header.day_columns)].to_numpy(dtype=np.float32)
    check_day_values(values, header.day_columns, file)
    if keep is not None:
        mask = chunk["store_id"].isin(keep).to_numpy()
        ids = ids.loc[mask]
        values = values[mask]
    days = pd.DataFrame(values.astype(np.int16), columns=list(header.day_columns))
    out = pd.concat([ids.reset_index(drop=True).astype("category"), days], axis=1)
    return out


def read_prices(
    path: Path,
    pairs: pd.DataFrame | None = None,
    chunk_rows: int = 500_000,
) -> pd.DataFrame:
    """Stream `sell_prices.csv`, keeping only the (store_id, item_id) pairs given.

    Every chunk gets vectorised checks (no missing values, positive prices, integral weeks)
    before filtering; the filtered result is validated against the price schema, including
    uniqueness of (store_id, item_id, wm_yr_wk).
    """
    file = path.name
    check_header(_read_header(path), PRICE_COLUMNS, file)
    wanted: pd.DataFrame | None = None
    if pairs is not None:
        wanted = pairs[["store_id", "item_id"]].astype("str").drop_duplicates()
    dtypes = {"store_id": "str", "item_id": "str", "wm_yr_wk": "float64", "sell_price": "float64"}
    parts: list[pd.DataFrame] = []
    try:
        reader = pd.read_csv(path, dtype=dtypes, chunksize=chunk_rows)
        with reader:
            for raw in reader:
                chunk: pd.DataFrame = raw
                _check_price_chunk(chunk, file)
                if wanted is not None:
                    chunk = chunk.merge(wanted, on=["store_id", "item_id"], how="inner")
                parts.append(chunk)
    except ValueError as exc:
        if isinstance(exc, DataValidationError):
            raise
        raise DataValidationError(file, None, f"unreadable values: {exc}") from exc
    prices = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=PRICE_COLUMNS)
    prices = prices.astype(
        {
            "store_id": "category",
            "item_id": "category",
            "wm_yr_wk": "int32",
            "sell_price": "float32",
        }
    )
    return validate_frame(PRICES_SCHEMA, prices, file)


def _check_price_chunk(chunk: pd.DataFrame, file: str) -> None:
    for column in PRICE_COLUMNS:
        if chunk[column].isna().any():
            raise DataValidationError(file, column, "missing value")
    price = chunk["sell_price"].to_numpy()
    if (price <= 0).any():
        raise DataValidationError(file, "sell_price", "prices must be positive")
    week = chunk["wm_yr_wk"].to_numpy()
    if (week != np.floor(week)).any() or (week <= 0).any():
        raise DataValidationError(file, "wm_yr_wk", "weeks must be positive integers")
