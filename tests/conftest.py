"""Shared fixtures: a tiny, hand-designed dataset with the exact shape of the M5 files.

`tiny_m5` writes calendar.csv (150 days from 2011-01-29), sales_train_evaluation.csv (24 series
over 140 days across 3 stores x 3 categories) and sell_prices.csv into a temporary data
directory. A few series are designed so tests can make exact claims about them:

- smooth, erratic, intermittent, lumpy: one clean example of each SBC pattern;
- stockout: a fast seller with a 30-day zero run in the middle of its history;
- late_launch: no sales for the first 40 days;
- never: never sells;
- missing_price: a steady seller whose price row for one week is deleted.

Every value is typed in this file; nothing is random. Selling-every-day series repeat a typed
14-day cycle; the intermittent and lumpy ones sell every 3rd or 4th day. Checked with
`descriptive_segments`: smooth ADI 1.00 / CV2 0.016, erratic ADI 1.00 / CV2 3.71,
intermittent ADI 2.98 / CV2 0.11, lumpy ADI 4.00 / CV2 0.81 (SBC cut-offs: ADI 1.32, CV2 0.49).
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from inventra.config import PipelineConfig, Settings

CALENDAR_DAYS = 150
SALES_DAYS = 140
STORES = ("CA_1", "TX_1", "WI_1")
CATEGORIES = ("FOODS", "HOBBIES", "HOUSEHOLD")
STOCKOUT_RUN = (59, 89)
LATE_LAUNCH_DAYS = 40
MISSING_PRICE_WEEK_INDEX = 5
FIRST_WEEK = 11101
EVENT_DAY_INDEX = 8
EVENTS = {
    EVENT_DAY_INDEX: ("SuperBowl", "Sporting", "", ""),
    16: ("ValentinesDay", "Cultural", "", ""),
    48: ("StPatricksDay", "Cultural", "Purim End", "Religious"),
}


@dataclass(frozen=True)
class TinyM5:
    """Paths and ground truth for the tiny M5 dataset."""

    data_dir: Path
    raw_dir: Path
    calendar_path: Path
    sales_path: Path
    prices_path: Path
    config: PipelineConfig
    sales_wide: pd.DataFrame
    kinds: dict[str, str] = field(default_factory=dict)

    @property
    def settings(self) -> Settings:
        """Settings pointing at the temporary data directory."""
        return Settings(data_dir=self.data_dir)


def _calendar() -> pd.DataFrame:
    dates = pd.date_range("2011-01-29", periods=CALENDAR_DAYS, freq="D")
    events = [EVENTS.get(index, ("", "", "", "")) for index in range(CALENDAR_DAYS)]
    dom = dates.day.to_numpy()
    return pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": FIRST_WEEK + np.arange(CALENDAR_DAYS) // 7,
            "weekday": dates.day_name(),
            "wday": (np.arange(CALENDAR_DAYS) % 7) + 1,
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{index + 1}" for index in range(CALENDAR_DAYS)],
            "event_name_1": [event[0] for event in events],
            "event_type_1": [event[1] for event in events],
            "event_name_2": [event[2] for event in events],
            "event_type_2": [event[3] for event in events],
            "snap_CA": ((dom >= 1) & (dom <= 10)).astype(int),
            "snap_TX": ((dom >= 11) & (dom <= 15)).astype(int),
            "snap_WI": ((dom >= 16) & (dom <= 20)).astype(int),
        }
    )


# Typed 14-day cycles, repeated over SALES_DAYS. Every value is at least 1, so these series
# sell every day (ADI = 1); their squared coefficient of variation (CV2) decides the class.
SMOOTH_CYCLE = (9, 8, 10, 7, 9, 11, 8, 9, 10, 8, 7, 9, 10, 9)  # CV2 about 0.02: smooth
ERRATIC_CYCLE = (1, 2, 1, 40, 2, 1, 2, 1, 2, 1, 2, 40, 1, 2)  # CV2 about 3.7: erratic
FAST_CYCLE = (11, 10, 12, 9, 11, 13, 10, 11, 12, 10, 9, 11, 12, 11)  # stockout series
SLOW_CYCLE = (6, 5, 7, 4, 6, 8, 5, 6, 7, 5, 4, 6, 7, 6)  # late-launch series

Maker = Callable[[int], np.ndarray]


def _cycle(values: tuple[int, ...]) -> Maker:
    """Repeat `values` over the sales days, rotated by `shift` so fillers are not identical."""

    def make(shift: int) -> np.ndarray:
        return np.resize(np.roll(np.array(values, dtype=np.int64), -shift), SALES_DAYS)

    return make


def _every(step: int, sizes: tuple[int, ...]) -> Maker:
    def make(_: int) -> np.ndarray:
        out = np.zeros(SALES_DAYS, dtype=np.int64)
        days = np.arange(0, SALES_DAYS, step)
        out[days] = np.resize(np.array(sizes), days.size)
        return out

    return make


_smooth = _cycle(SMOOTH_CYCLE)
_erratic = _cycle(ERRATIC_CYCLE)


def _stockout(shift: int) -> np.ndarray:
    out = _cycle(FAST_CYCLE)(shift)
    out[STOCKOUT_RUN[0] : STOCKOUT_RUN[1]] = 0
    return out


def _late_launch(shift: int) -> np.ndarray:
    out = _cycle(SLOW_CYCLE)(shift)
    out[:LATE_LAUNCH_DAYS] = 0
    return out


def _never(_: int) -> np.ndarray:
    return np.zeros(SALES_DAYS, dtype=np.int64)


DESIGNED: dict[str, Maker] = {
    "smooth": _smooth,
    "erratic": _erratic,
    "intermittent": _every(3, (1, 2)),
    "lumpy": _every(4, (1, 15)),
    "stockout": _stockout,
    "late_launch": _late_launch,
    "never": _never,
    "missing_price": _smooth,
}
FILLERS = (_smooth, _every(3, (1, 2)), _every(4, (1, 15)), _erratic)


def build_tiny_m5(data_dir: Path) -> TinyM5:
    """Write the tiny dataset under `data_dir/raw/m5` and return its description."""
    raw_dir = data_dir / "raw" / "m5"
    raw_dir.mkdir(parents=True)
    # Shifts keep the cycle-based series distinct from each other (missing_price is the smooth
    # cycle rotated by a week; fillers are rotated by their number plus one).
    shifts = {"missing_price": 7}
    makers = [(kind, make, shifts.get(kind, 0)) for kind, make in DESIGNED.items()] + [
        (f"filler_{i}", FILLERS[i % 4], i + 1) for i in range(16)
    ]

    rows: list[dict[str, object]] = []
    kinds: dict[str, str] = {}
    for number, (kind, make, shift) in enumerate(makers, start=1):
        store = STORES[number % 3]
        cat = CATEGORIES[(number // 3) % 3]
        item = f"{cat}_1_{number:03d}"
        series_id = f"{item}_{store}_evaluation"
        kinds[kind] = series_id
        values = make(shift)
        row: dict[str, object] = {
            "id": series_id,
            "item_id": item,
            "dept_id": f"{cat}_1",
            "cat_id": cat,
            "store_id": store,
            "state_id": store[:2],
        }
        row.update({f"d_{day + 1}": int(values[day]) for day in range(SALES_DAYS)})
        rows.append(row)
    sales = pd.DataFrame(rows)

    weeks = FIRST_WEEK + np.arange((CALENDAR_DAYS + 6) // 7)
    price_rows = []
    for number, row in enumerate(rows, start=1):
        for index, week in enumerate(weeks):
            if row["id"] == kinds["missing_price"] and index == MISSING_PRICE_WEEK_INDEX:
                continue
            price_rows.append(
                (row["store_id"], row["item_id"], int(week), 1.0 + 0.25 * (number % 5))
            )
    for week in weeks:
        price_rows.append(("CA_1", "FOODS_9_999", int(week), 3.5))
    prices = pd.DataFrame(price_rows, columns=["store_id", "item_id", "wm_yr_wk", "sell_price"])

    calendar_path = raw_dir / "calendar.csv"
    sales_path = raw_dir / "sales_train_evaluation.csv"
    prices_path = raw_dir / "sell_prices.csv"
    _calendar().to_csv(calendar_path, index=False)
    sales.to_csv(sales_path, index=False)
    prices.to_csv(prices_path, index=False)
    config = PipelineConfig(n_series=12, profile_end_day=120, chunk_rows=5, seed=7)
    return TinyM5(
        data_dir=data_dir,
        raw_dir=raw_dir,
        calendar_path=calendar_path,
        sales_path=sales_path,
        prices_path=prices_path,
        config=config,
        sales_wide=sales,
        kinds=kinds,
    )


@pytest.fixture
def tiny_m5(tmp_path: Path) -> TinyM5:
    """A fresh tiny M5 dataset in a temporary data directory."""
    return build_tiny_m5(tmp_path / "data")


@pytest.fixture
def tiny_panel(tiny_m5: TinyM5) -> pd.DataFrame:
    """The prepared panel with every eligible tiny series (all but the never-selling one)."""
    from inventra.data.pipeline import prepare

    config = tiny_m5.config.model_copy(update={"n_series": 100})
    return pd.read_parquet(prepare(tiny_m5.settings, config).panel_path)
