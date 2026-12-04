"""Leakage-safe features for direct multi-horizon forecasting.

Each row is (series, origin o, horizon h). Its target is the sale on day t = o + h. The rules:

- **Demand features use raw recorded sales on days 1..o only** (`observed_sales`). Availability
  masks are never used to build features. They only drop masked training targets, elsewhere.
  So a row's features can be recomputed from what was recorded at its origin.
- **Target-day features are known in advance:** weekday, day of month, month, week of year,
  event name and type, the SNAP flag for the series' state, and h.
- **Price is the last observed price on or before o**, held flat. The ratio to its 364-day mean
  and a "changed in the last 28 days" flag use prices on or before o only.
- **Static ids:** store, department and category. Item ids are deliberately excluded (a future
  ablation).

Every array index used for an origin o is at most o (1-based day numbers), and a perturbation
test checks that changing any day after o leaves every feature unchanged.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from inventra.data.schemas import FLAG_COLUMNS

STATIC_COLUMNS: tuple[str, ...] = ("store_id", "dept_id", "cat_id")
EVENT_COLUMNS: tuple[str, ...] = ("event_name_1", "event_type_1")
CATEGORICAL: tuple[str, ...] = (*STATIC_COLUMNS, *EVENT_COLUMNS, "wday")
N_LAGS = 7
N_SAME_WEEKDAY = 4
MEAN_WINDOWS: tuple[int, ...] = (7, 28, 56, 112, 364)
SHARE_WINDOWS: tuple[int, ...] = (28, 112)
PRICE_WINDOW = 364
PRICE_CHANGE_DAYS = 28
UNKNOWN = -1


def feature_names() -> list[str]:
    """Feature columns, in model order."""
    names = [f"lag_{k}" for k in range(1, N_LAGS + 1)]
    names += [f"same_wday_{k}" for k in range(1, N_SAME_WEEKDAY + 1)]
    names += [f"mean_{w}" for w in MEAN_WINDOWS]
    names += ["std_28", *(f"share_sell_{w}" for w in SHARE_WINDOWS)]
    names += ["days_since_sale", "adi", "cv2"]
    names += ["price", "price_ratio_364", "price_changed_28"]
    names += ["h", "wday", "dom", "month", "week", "snap", *EVENT_COLUMNS, *STATIC_COLUMNS]
    return names


@dataclass(frozen=True)
class FeatureSchema:
    """Feature order plus category vocabularies, saved with every model."""

    features: tuple[str, ...]
    categorical: tuple[str, ...]
    vocab: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def to_json(self) -> str:
        """Serialise for saving next to a model."""
        data = asdict(self)
        data["vocab"] = {key: list(values) for key, values in self.vocab.items()}
        return json.dumps(data, indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "FeatureSchema":
        """Rebuild a schema saved with `to_json`."""
        data = json.loads(text)
        return cls(
            tuple(data["features"]),
            tuple(data["categorical"]),
            {key: tuple(values) for key, values in data["vocab"].items()},
        )


@dataclass(frozen=True)
class SeriesArrays:
    """Per-series arrays covering days 1..T (column j is day j + 1)."""

    ids: NDArray[np.str_]
    sales: NDArray[np.float64]
    target: NDArray[np.float64]
    price: NDArray[np.float64]
    static: pd.DataFrame
    state: NDArray[np.str_]

    @property
    def n_days(self) -> int:
        """Last day covered (T)."""
        return int(self.sales.shape[1])


def series_arrays(history: pd.DataFrame) -> SeriesArrays:
    """Reshape a forecaster history frame into per-series arrays, checking it is complete."""
    present = [name for name in FLAG_COLUMNS if name in history.columns]
    if present:
        raise ValueError(f"features must not be built from availability flags: {present}")
    ordered = history.sort_values(["id", "d_num"], kind="stable")
    ids = pd.unique(ordered["id"].astype("str").to_numpy()).astype(str)
    n_series = len(ids)
    days = ordered["d_num"].to_numpy()
    n_days = len(ordered) // max(n_series, 1)
    if (
        n_series == 0
        or len(ordered) % n_series
        or not np.array_equal(days, np.tile(np.arange(1, n_days + 1), n_series))
    ):
        raise ValueError("history must cover days 1..T for every series with no gaps")

    def matrix(column: str) -> NDArray[np.float64]:
        return ordered[column].to_numpy(dtype=np.float64).reshape(n_series, n_days)

    first = ordered.groupby(ordered["id"].astype("str"), sort=False).first()
    static = first.loc[ids, list(STATIC_COLUMNS)].astype("str").reset_index(drop=True)
    return SeriesArrays(
        ids,
        matrix("observed_sales"),
        matrix("target"),
        matrix("sell_price"),
        static,
        first.loc[ids, "state_id"].astype("str").to_numpy(),
    )


@dataclass(frozen=True)
class Calendar:
    """Known-in-advance calendar values indexed by day number (index 0 unused)."""

    wday: NDArray[np.int64]
    dom: NDArray[np.int64]
    month: NDArray[np.int64]
    week: NDArray[np.int64]
    events: Mapping[str, NDArray[np.object_]]
    snap: Mapping[str, NDArray[np.float64]]

    @property
    def last_day(self) -> int:
        """Last day number covered."""
        return int(self.wday.size - 1)


def calendar_from(frames: Sequence[pd.DataFrame]) -> Calendar:
    """Collect calendar values by day (and SNAP by state) from history and future frames."""
    rows = pd.concat(
        [frame[["d_num", "date", "state_id", "snap", *EVENT_COLUMNS]] for frame in frames],
        ignore_index=True,
    )
    rows = rows.astype({"state_id": "str"})
    by_day = rows.drop_duplicates("d_num").set_index("d_num").sort_index()
    last = int(by_day.index.max())
    index = np.arange(last + 1)
    dates = pd.to_datetime(by_day["date"]).reindex(index)
    events = {
        name: by_day[name].astype("object").reindex(index).to_numpy(dtype=object)
        for name in EVENT_COLUMNS
    }
    snap = {
        str(state): group.drop_duplicates("d_num")
        .set_index("d_num")["snap"]
        .reindex(index)
        .to_numpy(dtype=np.float64)
        for state, group in rows.groupby("state_id")
    }
    iso = dates.dt.isocalendar()
    return Calendar(
        wday=dates.dt.day_of_week.fillna(-1).to_numpy().astype(np.int64),
        dom=dates.dt.day.fillna(-1).to_numpy().astype(np.int64),
        month=dates.dt.month.fillna(-1).to_numpy().astype(np.int64),
        week=iso["week"].astype("float64").fillna(-1).to_numpy().astype(np.int64),
        events=events,
        snap=snap,
    )


def make_schema(arrays: SeriesArrays, calendar: Calendar) -> FeatureSchema:
    """Fix the feature order and category vocabularies from training data."""
    vocab = {name: tuple(sorted(arrays.static[name].unique())) for name in STATIC_COLUMNS}
    for name in EVENT_COLUMNS:
        values = {str(v) for v in calendar.events[name] if isinstance(v, str) and v}
        vocab[name] = tuple(sorted(values))
    return FeatureSchema(tuple(feature_names()), CATEGORICAL, vocab)


def _codes(
    values: Sequence[object] | NDArray[np.object_], vocab: Sequence[str]
) -> NDArray[np.float64]:
    lookup = {value: index for index, value in enumerate(vocab)}
    return np.array(
        [lookup.get(str(v), UNKNOWN) if isinstance(v, str) and v else UNKNOWN for v in values],
        dtype=np.float64,
    )


def _cumsum(values: NDArray[np.float64]) -> NDArray[np.float64]:
    out = np.zeros((values.shape[0], values.shape[1] + 1))
    np.cumsum(values, axis=1, out=out[:, 1:])
    return out


def build_rows(
    arrays: SeriesArrays,
    calendar: Calendar,
    origins: Sequence[int],
    horizon: int,
    schema: FeatureSchema,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Feature rows for every series, origin and h = 1..horizon.

    Returns (features, meta). `meta` holds id, origin, h, target_day and target (the masked
    training target, or NaN when masked or beyond the history).
    """
    n_series, n_days = arrays.sales.shape
    if any(o < 1 or o > n_days for o in origins):
        raise ValueError("every origin must lie within the history (1..T)")
    if any(o + horizon > calendar.last_day for o in origins):
        raise ValueError("the calendar must cover every target day")
    sales = arrays.sales
    cs = _cumsum(sales)
    cs2 = _cumsum(sales**2)
    cnz = _cumsum((sales > 0).astype(np.float64))
    day = np.arange(1, n_days + 1, dtype=np.float64)
    last_sale = np.maximum.accumulate(np.where(sales > 0, day, 0.0), axis=1)
    first_sale = np.where((sales > 0).any(axis=1), np.argmax(sales > 0, axis=1) + 1, np.inf)
    price_ff = pd.DataFrame(arrays.price).ffill(axis=1).to_numpy(dtype=np.float64)
    price_sum = _cumsum(np.nan_to_num(arrays.price))
    price_cnt = _cumsum((~np.isnan(arrays.price)).astype(np.float64))
    static_codes = {
        name: _codes(arrays.static[name].to_numpy(dtype=object), schema.vocab[name])
        for name in STATIC_COLUMNS
    }
    snap_by_series = np.vstack(
        [calendar.snap.get(state, np.zeros(calendar.last_day + 1)) for state in arrays.state]
    )
    feature_parts: list[NDArray[np.float64]] = []
    meta_parts: list[pd.DataFrame] = []
    h = np.arange(1, horizon + 1)
    for o in origins:
        col: dict[str, NDArray[np.float64]] = {}
        for k in range(1, N_LAGS + 1):
            d = o - k + 1
            col[f"lag_{k}"] = sales[:, d - 1] if d >= 1 else np.full(n_series, np.nan)
        for w in MEAN_WINDOWS:
            start = max(o - w, 0)
            col[f"mean_{w}"] = (cs[:, o] - cs[:, start]) / (o - start)
        start = max(o - 28, 0)
        n = o - start
        mean28 = (cs[:, o] - cs[:, start]) / n
        col["std_28"] = np.sqrt(np.maximum((cs2[:, o] - cs2[:, start]) / n - mean28**2, 0.0))
        for w in SHARE_WINDOWS:
            start = max(o - w, 0)
            col[f"share_sell_{w}"] = (cnz[:, o] - cnz[:, start]) / (o - start)
        last = last_sale[:, o - 1]
        col["days_since_sale"] = np.where(last > 0, o - last, np.nan)
        n_nz = cnz[:, o]
        launched = first_sale <= o
        with np.errstate(divide="ignore", invalid="ignore"):
            col["adi"] = np.where(launched & (n_nz > 0), (o - first_sale + 1) / n_nz, np.nan)
            mean_size = cs[:, o] / n_nz
            var_size = np.maximum(cs2[:, o] / n_nz - mean_size**2, 0.0)
            col["cv2"] = np.where(n_nz >= 2, var_size / mean_size**2, np.nan)
            start = max(o - PRICE_WINDOW, 0)
            mean_price = (price_sum[:, o] - price_sum[:, start]) / (
                price_cnt[:, o] - price_cnt[:, start]
            )
            col["price"] = price_ff[:, o - 1]
            col["price_ratio_364"] = col["price"] / mean_price
        before = o - PRICE_CHANGE_DAYS
        col["price_changed_28"] = (
            np.where(
                np.isnan(price_ff[:, before - 1]) | np.isnan(col["price"]),
                np.nan,
                (price_ff[:, before - 1] != col["price"]).astype(np.float64),
            )
            if before >= 1
            else np.full(n_series, np.nan)
        )
        target_days = o + h
        rows: dict[str, NDArray[np.float64]] = {}
        for name, values in col.items():
            rows[name] = np.repeat(values, horizon)
        for k in range(1, N_SAME_WEEKDAY + 1):
            back = 7 * (np.ceil(h / 7).astype(int) + k - 1)
            src = target_days - back
            vals = np.where(src >= 1, sales[:, np.clip(src - 1, 0, None)], np.nan)
            rows[f"same_wday_{k}"] = vals.reshape(-1)
        rows["h"] = np.tile(h, n_series).astype(np.float64)
        rows["wday"] = np.tile(calendar.wday[target_days], n_series).astype(np.float64)
        rows["dom"] = np.tile(calendar.dom[target_days], n_series).astype(np.float64)
        rows["month"] = np.tile(calendar.month[target_days], n_series).astype(np.float64)
        rows["week"] = np.tile(calendar.week[target_days], n_series).astype(np.float64)
        rows["snap"] = snap_by_series[:, target_days].reshape(-1)
        for name in EVENT_COLUMNS:
            codes = _codes(calendar.events[name][target_days], schema.vocab[name])
            rows[name] = np.tile(codes, n_series)
        for name in STATIC_COLUMNS:
            rows[name] = np.repeat(static_codes[name], horizon)
        feature_parts.append(np.column_stack([rows[name] for name in schema.features]))
        in_history = target_days <= n_days
        target = np.full((n_series, horizon), np.nan)
        target[:, in_history] = arrays.target[:, target_days[in_history] - 1]
        meta_parts.append(
            pd.DataFrame(
                {
                    "id": np.repeat(arrays.ids, horizon),
                    "origin": o,
                    "h": rows["h"].astype(np.int64),
                    "target_day": np.tile(target_days, n_series),
                    "target": target.reshape(-1),
                }
            )
        )
    features = pd.DataFrame(
        np.vstack(feature_parts).astype(np.float32), columns=list(schema.features)
    )
    return features, pd.concat(meta_parts, ignore_index=True)
