"""Compact storage for daily sales: encode a dense panel into rows worth storing, and back.

A dense panel has one row per series per day, from the dataset's first day to its last. Most
of those rows say nothing: the item did not sell. Storage keeps only what cannot be implied.

- **Sales rows** (`daily_sales`): a row is left out when it equals the row that storage
  implies for that day. Before the series' first day (`series.first_day`), that is a
  pre-launch day: no units, no returns, status `prelaunch`. From the first day on, it is a zero:
  0 units, no returns, and the dataset's implied zero status
  (`datasets.implicit_zero_status`). Every other row is stored, so a missing day, a sale, a
  return, or a zero with a different status always has a row.
- **Prices** (`series_prices`): one row per price change of a series (a run starts on
  `from_day` and lasts until the next change). An unknown price is a run with price NULL.
- **Calendar** (`calendar_days`): SNAP flag and event name per store and day, which are the
  same for every item of the store.
- **Day numbers:** `d_num` counts days from `datasets.first_d_num` on the dataset's first day.

The implied zero status is the most common status among a dataset's implied-eligible zero
rows: `observed` for daily files with explicit zero rows, `zero_filled` for bill lines whose
absent days were filled with zeros. Zeros with the other status are stored, so provenance is
never lost. `decode(encode(panel))` returns the panel exactly.
"""

from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

PRELAUNCH = "prelaunch"
DEFAULT_ZERO_STATUS = "observed"
SALES_COLUMNS = ("series_id", "day", "d_num", "units", "returns_units", "day_status")
PRICE_COLUMNS = ("series_id", "from_day", "price")
CALENDAR_COLUMNS = ("store_id", "day", "snap", "event_name")
DENSE_COLUMNS = (
    "series_id",
    "store_id",
    "day",
    "d_num",
    "units",
    "returns_units",
    "day_status",
    "sell_price",
    "snap",
    "event_name",
)


class SparseEncodingError(ValueError):
    """The panel does not have the shape compact storage needs."""


@dataclass(frozen=True)
class Encoded:
    """A dense panel in compact form (frames use the column tuples above)."""

    sales: pd.DataFrame
    prices: pd.DataFrame
    calendar: pd.DataFrame
    first_days: dict[str, date | None]
    stores: dict[str, str]
    implicit_zero_status: str
    first_day: date
    last_day: date
    first_d_num: int
    counts: dict[str, int] = field(default_factory=dict)


def _same(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise equality where NaN equals NaN."""
    same: np.ndarray = (a == b) | (np.isnan(a) & np.isnan(b))
    return same


def encode(dense: pd.DataFrame) -> Encoded:
    """Compact form of a dense panel with the columns in `DENSE_COLUMNS`.

    Every series must have exactly one row for every day from the panel's first day to its last,
    with `d_num` increasing by one per day, and SNAP and event must agree across a store's items
    on each day.
    """
    missing = [c for c in DENSE_COLUMNS if c not in dense.columns]
    if missing:
        raise SparseEncodingError(f"panel lacks columns {missing}")
    frame = dense.loc[:, list(DENSE_COLUMNS)].copy()
    frame["day"] = pd.to_datetime(frame["day"]).dt.normalize()
    frame = frame.sort_values(["series_id", "day"], kind="stable").reset_index(drop=True)
    first = frame["day"].min()
    last = frame["day"].max()
    n_days = int((last - first).days) + 1
    series_ids = frame["series_id"].astype(str).unique()
    n_series = len(series_ids)
    if len(frame) != n_series * n_days:
        raise SparseEncodingError(
            f"panel has {len(frame)} rows; {n_series} series x {n_days} days need "
            f"{n_series * n_days} (every series needs every day)"
        )
    day_index = (frame["day"] - first).dt.days.to_numpy().reshape(n_series, n_days)
    if not (day_index == np.arange(n_days)[None, :]).all():
        raise SparseEncodingError("every series needs exactly one row per day")
    d_num = frame["d_num"].astype(np.int64).to_numpy().reshape(n_series, n_days)
    offset = d_num - np.arange(n_days)[None, :]
    if not (offset == offset[0, 0]).all():
        raise SparseEncodingError("d_num must increase by one per day from the first day")
    first_d_num = int(offset[0, 0])

    units = pd.to_numeric(frame["units"], errors="coerce").to_numpy(np.float64)
    returns = pd.to_numeric(frame["returns_units"], errors="coerce").to_numpy(np.float64)
    status = frame["day_status"].astype(str).to_numpy()
    grid_units = units.reshape(n_series, n_days)
    grid_returns = returns.reshape(n_series, n_days)
    grid_status = status.reshape(n_series, n_days)

    prelaunch_like = np.isnan(grid_units) & np.isnan(grid_returns) & (grid_status == PRELAUNCH)
    launched = ~prelaunch_like
    has_launch = launched.any(axis=1)
    first_index = np.where(has_launch, launched.argmax(axis=1), n_days)
    after = np.arange(n_days)[None, :] >= first_index[:, None]
    zero_like = (grid_units == 0) & np.isnan(grid_returns) & after
    tally = Counter(grid_status[zero_like].tolist())
    implicit = (
        sorted(tally.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        if tally
        else DEFAULT_ZERO_STATUS
    )
    implied = ~after | (zero_like & (grid_status == implicit))
    explicit = ~implied.reshape(-1)

    sales = pd.DataFrame(
        {
            "series_id": frame["series_id"].astype(str).to_numpy()[explicit],
            "day": frame["day"].dt.date.to_numpy()[explicit],
            "d_num": d_num.reshape(-1)[explicit],
            "units": units[explicit],
            "returns_units": returns[explicit],
            "day_status": status[explicit],
        }
    )

    price = pd.to_numeric(frame["sell_price"], errors="coerce").to_numpy(np.float64)
    grid_price = price.reshape(n_series, n_days)
    change = np.ones((n_series, n_days), dtype=bool)
    change[:, 1:] = ~_same(grid_price[:, 1:], grid_price[:, :-1])
    flat_change = change.reshape(-1)
    prices = pd.DataFrame(
        {
            "series_id": frame["series_id"].astype(str).to_numpy()[flat_change],
            "from_day": frame["day"].dt.date.to_numpy()[flat_change],
            "price": price[flat_change],
        }
    )

    events = frame["event_name"].astype(object)
    has_event = events.notna().to_numpy()
    calendar_rows = pd.DataFrame(
        {
            "store_id": frame["store_id"].astype(str).to_numpy(),
            "day": frame["day"].to_numpy(),
            "snap": frame["snap"].astype(np.int64).to_numpy(),
            "has_event": has_event,
            "event_text": np.where(has_event, events.astype(str).to_numpy(), ""),
        }
    ).drop_duplicates()
    if calendar_rows.duplicated(["store_id", "day"]).any():
        raise SparseEncodingError("SNAP or event differ between items of one store on one day")
    calendar_rows["event_name"] = pd.Series(
        [
            text if flag else None
            for text, flag in zip(
                calendar_rows["event_text"], calendar_rows["has_event"], strict=True
            )
        ],
        index=calendar_rows.index,
        dtype=object,
    )
    calendar_rows["day"] = calendar_rows["day"].dt.date
    calendar_rows = calendar_rows.loc[:, list(CALENDAR_COLUMNS)]
    calendar = calendar_rows.sort_values(["store_id", "day"]).reset_index(drop=True)

    first_days: dict[str, date | None] = {
        str(sid): (first + pd.Timedelta(days=int(k))).date() if k < n_days else None
        for sid, k in zip(series_ids, first_index, strict=True)
    }
    stores = dict(
        frame.drop_duplicates("series_id")[["series_id", "store_id"]]
        .astype(str)
        .itertuples(index=False, name=None)
    )
    return Encoded(
        sales=sales,
        prices=prices,
        calendar=calendar,
        first_days=first_days,
        stores=stores,
        implicit_zero_status=implicit,
        first_day=first.date(),
        last_day=last.date(),
        first_d_num=first_d_num,
        counts={
            "dense_rows": len(frame),
            "sales_rows": len(sales),
            "price_rows": len(prices),
            "calendar_rows": len(calendar),
        },
    )


def decode(
    *,
    sales: pd.DataFrame,
    prices: pd.DataFrame,
    calendar: pd.DataFrame,
    first_days: dict[str, date | None],
    stores: dict[str, str],
    implicit_zero_status: str,
    first_day: date,
    last_day: date,
    first_d_num: int,
    cutoff: date | None = None,
) -> pd.DataFrame:
    """The dense panel (columns `DENSE_COLUMNS`, sorted by series and day) up to `cutoff`."""
    end = last_day if cutoff is None else min(last_day, cutoff)
    n_days = (end - first_day).days + 1
    series_ids = sorted(first_days)
    if n_days <= 0 or not series_ids:
        return pd.DataFrame({c: pd.Series(dtype=object) for c in DENSE_COLUMNS})
    n_series = len(series_ids)
    position = {sid: k for k, sid in enumerate(series_ids)}
    start = pd.Timestamp(first_day)

    launch = np.array(
        [
            n_days if first_days[sid] is None else (first_days[sid] - first_day).days  # type: ignore[operator]
            for sid in series_ids
        ]
    )
    after = np.arange(n_days)[None, :] >= launch[:, None]
    units = np.where(after, 0.0, np.nan)
    returns = np.full((n_series, n_days), np.nan)
    status = np.where(after, implicit_zero_status, PRELAUNCH).astype(object)

    if len(sales):
        rows = sales[pd.to_datetime(sales["day"]) <= pd.Timestamp(end)]
        r = rows["series_id"].astype(str).map(position).to_numpy()
        c = (pd.to_datetime(rows["day"]) - start).dt.days.to_numpy()
        units[r, c] = pd.to_numeric(rows["units"], errors="coerce").to_numpy(np.float64)
        returns[r, c] = pd.to_numeric(rows["returns_units"], errors="coerce").to_numpy(np.float64)
        status[r, c] = rows["day_status"].astype(str).to_numpy()

    price = np.full((n_series, n_days), np.nan)
    has_price = np.zeros((n_series, n_days), dtype=bool)
    if len(prices):
        runs = prices[pd.to_datetime(prices["from_day"]) <= pd.Timestamp(end)]
        r = runs["series_id"].astype(str).map(position).to_numpy()
        c = (pd.to_datetime(runs["from_day"]) - start).dt.days.to_numpy()
        price[r, c] = pd.to_numeric(runs["price"], errors="coerce").to_numpy(np.float64)
        has_price[r, c] = True
    # forward-fill each run until the next change (a NULL run stays NULL)
    marker = np.where(has_price, np.arange(n_days)[None, :], 0)
    np.maximum.accumulate(marker, axis=1, out=marker)
    price = np.take_along_axis(price, marker, axis=1)

    store_list = np.array([stores[sid] for sid in series_ids], dtype=object)
    snap = np.zeros((n_series, n_days), dtype=np.int64)
    event = np.full((n_series, n_days), None, dtype=object)
    if len(calendar):
        cal = calendar[pd.to_datetime(calendar["day"]) <= pd.Timestamp(end)]
        cal_c = (pd.to_datetime(cal["day"]) - start).dt.days.to_numpy()
        by_store: dict[str, Any] = {}
        for store_id, idx in cal.groupby(cal["store_id"].astype(str)).indices.items():
            snap_row = np.zeros(n_days, dtype=np.int64)
            event_row = np.full(n_days, None, dtype=object)
            snap_row[cal_c[idx]] = cal["snap"].to_numpy(np.int64)[idx]
            names = cal["event_name"].to_numpy(dtype=object)[idx]
            event_row[cal_c[idx]] = [None if pd.isna(n) else n for n in names]
            by_store[str(store_id)] = (snap_row, event_row)
        for k, store_id in enumerate(store_list):
            if store_id in by_store:
                snap[k], event[k] = by_store[store_id]

    days = pd.date_range(start, periods=n_days, freq="D")
    return pd.DataFrame(
        {
            "series_id": np.repeat(np.array(series_ids, dtype=object), n_days),
            "store_id": np.repeat(store_list, n_days),
            "day": np.tile(days.date, n_series),
            "d_num": np.tile(np.arange(first_d_num, first_d_num + n_days), n_series),
            "units": units.reshape(-1),
            "returns_units": returns.reshape(-1),
            "day_status": status.reshape(-1),
            "sell_price": price.reshape(-1),
            "snap": snap.reshape(-1),
            "event_name": pd.Series(event.reshape(-1), dtype=object),
        }
    )
