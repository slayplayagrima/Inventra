"""End to end on real data: the M5 sample written as bill lines, imported, loaded and forecast.

M5 records daily totals, so each (store, item, day) with sales becomes one bill line carrying
that day's units; nothing is invented. The same slice is also written as the daily import file
(as `scripts/m5_to_import_csv.py` does) to check that both formats give the same demand.

The prepared M5 panel lives under the git-ignored `data/processed/`, so these tests run only on
a machine where it was prepared (`inventra-data prepare`) and are skipped elsewhere (CI).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import func, select

from inventra.config import PipelineConfig
from inventra.db.migrate import upgrade
from inventra.db.models import DailySales, Forecast, Series
from inventra.db.session import make_engine, session_factory
from inventra.ingest import SalesImport, import_sales
from inventra.services import batch

ROOT = Path(__file__).resolve().parents[2]
PANELS = sorted((ROOT / "data" / "processed").glob("m5_panel_*.parquet"))
STORE = "CA_1"
DAYS = 400
COLUMNS = ["date", "store_id", "item_id", "units", "sell_price", "dept_id", "cat_id", "state_id"]

pytestmark = pytest.mark.skipif(
    not PANELS, reason="the M5 sample is not prepared locally (data/processed is git-ignored)"
)


@pytest.fixture(scope="module")
def m5_slice() -> pd.DataFrame:
    """One store's series over the last `DAYS` days, from each item's first sale on."""
    panel = pd.read_parquet(
        PANELS[-1],
        columns=["date", "store_id", "item_id", "sales", "sell_price", "dept_id", "cat_id",
                 "state_id"],
    )  # fmt: skip
    panel = panel[panel["store_id"] == STORE]
    panel = panel[panel["date"] > panel["date"].max() - pd.Timedelta(days=DAYS)]
    frame = panel.rename(columns={"sales": "units"}).sort_values(["item_id", "date"])
    for name in ("store_id", "item_id", "dept_id", "cat_id", "state_id"):
        frame[name] = frame[name].astype(str)
    frame["units"] = frame["units"].astype(int)
    launched = (frame["units"] > 0).groupby(frame["item_id"]).cumsum() > 0
    return frame[launched].reset_index(drop=True)


def _csv(frame: pd.DataFrame) -> bytes:
    out = frame.assign(date=frame["date"].dt.strftime("%Y-%m-%d"))
    return out[COLUMNS].to_csv(index=False, float_format="%.2f").encode()


@pytest.fixture(scope="module")
def imports(m5_slice: pd.DataFrame) -> tuple[SalesImport, SalesImport]:
    daily = import_sales(_csv(m5_slice), missing_day_policy="zero")
    lines = import_sales(
        _csv(m5_slice[m5_slice["units"] > 0]), missing_day_policy="zero", format="lines"
    )
    return daily, lines


def test_bill_lines_give_the_same_demand_as_the_daily_file(
    imports: tuple[SalesImport, SalesImport],
) -> None:
    daily, lines = imports
    keys = ["item_id", "date"]
    merged = daily.panel.merge(lines.panel, on=keys, suffixes=("_daily", "_lines"))
    assert len(merged) == len(daily.panel) == len(lines.panel)
    assert (merged["day_status_daily"] != "zero_filled").all()  # M5 rows are complete
    counted = merged["day_status_lines"].isin(["observed", "zero_filled"])
    np.testing.assert_array_equal(
        merged.loc[counted, "sales_lines"], merged.loc[counted, "sales_daily"]
    )
    # A day without any line in the store is a store gap (missing), never zero demand. In the
    # daily file those are exactly the days on which no item of the store sold anything.
    gap = merged["day_status_lines"] == "store_gap"
    store_total = daily.panel.groupby("date")["sales"].sum()
    assert set(merged.loc[gap, "date"]) == set(store_total[store_total == 0].index)
    assert merged.loc[gap, "sales_lines"].isna().all()
    assert (merged["day_status_lines"] == "prelaunch").sum() == (
        merged["day_status_daily"] == "prelaunch"
    ).sum()
    priced = counted & (merged["sales_daily"] > 0)
    np.testing.assert_allclose(
        merged.loc[priced, "sell_price_lines"], merged.loc[priced, "sell_price_daily"], atol=1e-6
    )
    report = lines.gap_report
    assert report["format"] == "lines" and report["returns"]["units_returned"] == 0.0
    gap_days = sorted(str(d.date()) for d in set(merged.loc[gap, "date"]))
    assert report["stores"][STORE]["dates"] == gap_days and len(gap_days) == 1  # Christmas


def test_bill_lines_load_and_forecast(
    imports: tuple[SalesImport, SalesImport], tmp_path: Path
) -> None:
    _, lines = imports
    url = f"sqlite:///{tmp_path / 'm5_lines.db'}"
    upgrade(url)
    factory = session_factory(make_engine(url))
    batch.load_dataset(
        factory,
        lines.panel,
        lines.dataset_id,
        "M5 sample as bill lines (test)",
        origin="import",
        metadata=lines.metadata,
    )
    run_id = batch.run_forecast(factory, lines.dataset_id, PipelineConfig())
    with factory() as session:
        n_series = session.scalar(
            select(func.count()).select_from(Series).where(Series.dataset_id == lines.dataset_id)
        )
        missing = session.scalar(
            select(func.count()).select_from(DailySales).where(DailySales.units.is_(None))
        )
        means = session.scalars(select(Forecast.mean).where(Forecast.model_run_id == run_id)).all()
    assert n_series == lines.gap_report["n_series_kept"]
    assert missing > 0  # store gaps and pre-launch days are stored as missing
    assert len(means) == n_series * batch.HORIZON
    assert min(means) >= 0.0 and np.isfinite(means).all()
