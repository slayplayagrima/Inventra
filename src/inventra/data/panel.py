"""Build the long daily panel from wide sales, the calendar and weekly prices.

One row per (series, day). Each row carries the series ids, `d_num`, `date`, `wm_yr_wk`,
`sales`, the calendar events, the SNAP flag for the row's own state and the weekly price.
Prices are left-joined, so weeks without a price row keep `sell_price` missing; nothing is
imputed. Sales values are copied unchanged from the wide input.
"""

import numpy as np
import pandas as pd

from inventra.data.errors import DataValidationError
from inventra.data.schemas import (
    EVENT_COLUMNS,
    PANEL_BASE_SCHEMA,
    SALES_ID_COLUMNS,
    STATES,
    validate_frame,
)

PANEL_SOURCE = "panel"


def _day_columns(sales_wide: pd.DataFrame) -> list[str]:
    days = [str(name) for name in sales_wide.columns if str(name).startswith("d_")]
    if not days:
        raise DataValidationError(PANEL_SOURCE, None, "sales input has no d_ columns")
    return days


def build_panel(
    sales_wide: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame
) -> pd.DataFrame:
    """Melt wide sales to long form and join calendar features and prices.

    The result is sorted by `id` then `date`, checked to have the same complete, gap-free day
    range for every series, and validated against the base panel schema.
    """
    days = _day_columns(sales_wide)
    wide = sales_wide.astype({name: "str" for name in SALES_ID_COLUMNS})
    wide = wide.sort_values("id", kind="stable").reset_index(drop=True)
    n_series, n_days = len(wide), len(days)
    d_nums = np.array([int(name[2:]) for name in days], dtype=np.int16)

    row_series = np.repeat(np.arange(n_series), n_days)
    panel = wide.loc[row_series, list(SALES_ID_COLUMNS)].reset_index(drop=True)
    panel["d_num"] = np.tile(d_nums, n_series)
    panel["sales"] = wide[days].to_numpy(dtype=np.int16).reshape(-1)

    cal = calendar.set_index("d_num")
    positions = cal.index.get_indexer(pd.Index(d_nums))
    if (positions < 0).any():
        missing = int(d_nums[positions < 0][0])
        raise DataValidationError("calendar.csv", "d", f"no calendar row for day d_{missing}")
    day_pos = np.tile(positions, n_series)
    panel["date"] = cal["date"].to_numpy()[day_pos]
    panel["wm_yr_wk"] = cal["wm_yr_wk"].to_numpy(dtype=np.int32)[day_pos]
    for name in EVENT_COLUMNS:
        panel[name] = pd.Categorical(cal[name].to_numpy()[day_pos])

    snap_matrix = cal[[f"snap_{state}" for state in STATES]].to_numpy(dtype=np.int8)
    state_index = {state: index for index, state in enumerate(STATES)}
    state_codes = panel["state_id"].map(state_index)
    if state_codes.isna().any():
        bad = panel.loc[state_codes.isna(), "state_id"].iloc[0]
        raise DataValidationError(
            "sales_train_evaluation.csv", "state_id", f"unknown state {bad!r}"
        )
    panel["snap"] = snap_matrix[day_pos, state_codes.to_numpy(dtype=np.int64)]

    panel = _join_prices(panel, prices)
    panel = panel.sort_values(["id", "date"], kind="stable").reset_index(drop=True)
    for name in SALES_ID_COLUMNS:
        panel[name] = panel[name].astype("category")
    _check_complete_index(panel, n_days)
    ordered = [
        *SALES_ID_COLUMNS,
        "d_num",
        "date",
        "wm_yr_wk",
        "sales",
        *EVENT_COLUMNS,
        "snap",
        "sell_price",
    ]
    return validate_frame(PANEL_BASE_SCHEMA, panel[ordered], PANEL_SOURCE)


def _join_prices(panel: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    keys = ["store_id", "item_id", "wm_yr_wk"]
    price_table = prices[[*keys, "sell_price"]].astype({"store_id": "str", "item_id": "str"})
    if price_table.duplicated(keys).any():
        raise DataValidationError("sell_prices.csv", "wm_yr_wk", "duplicate (store, item, week)")
    joined = panel.merge(price_table, on=keys, how="left", validate="many_to_one", sort=False)
    joined["sell_price"] = joined["sell_price"].astype("float32")
    return joined


def _check_complete_index(panel: pd.DataFrame, n_days: int) -> None:
    """Every series must cover the same days with no gaps."""
    sizes = panel.groupby("id", observed=True).size()
    if (sizes != n_days).any():
        bad = sizes[sizes != n_days].index[0]
        raise DataValidationError(PANEL_SOURCE, "date", f"series {bad!r} has {sizes[bad]} days")
    dates = panel["date"].to_numpy().reshape(-1, n_days)
    if not (dates == dates[:1]).all():
        raise DataValidationError(PANEL_SOURCE, "date", "series do not share one day range")
    steps = np.diff(dates[0]).astype("timedelta64[D]").astype(np.int64)
    if (steps != 1).any():
        raise DataValidationError(PANEL_SOURCE, "date", "day range has gaps")
