"""The supply planner end to end on the real Online Retail II extract.

Sales are the real extract (closed on Saturdays, cancellations on bills starting with "C").
Supplier terms, open orders and counts are the hand-written fixtures in
tests/ingest/fixtures/catalog (test values, not real supplier terms), and the calibration below
is a hand-written test export (W = 9 and 14 days, service levels 0.90 and 0.95).
"""

import json
import math
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from inventra.config import PipelineConfig
from inventra.db.migrate import upgrade
from inventra.db.models import Forecast, ModelRun, Recommendation
from inventra.db.session import make_engine, session_factory
from inventra.ingest import import_sales
from inventra.services import batch, catalog

ROOT = Path(__file__).resolve().parents[2]
RETAIL = ROOT / "tests" / "fixtures" / "online_retail_ii"
CATALOG = ROOT / "tests" / "ingest" / "fixtures" / "catalog"
SALES_ARGS: dict[str, Any] = {
    "missing_day_policy": "zero",
    "format": "lines",
    "timezone": "Europe/London",
    "closed_weekdays": "SAT",
    "return_bill_prefix": "C",
    "column_mapping": {
        "item_id": "StockCode",
        "units": "Quantity",
        "timestamp": "InvoiceDate",
        "sell_price": "Price",
        "bill_id": "Invoice",
    },
}
# Per segment and service level; smooth at 0.90 is not validated, the rest at 0.90 are.
STATUS = {0.9: "validated", 0.95: "not_validated"}


def _calibration() -> bytes:
    entries = [
        {
            "model": "kalman_ll_s7",
            "segment": segment,
            "lead_time_days": lead,
            "review_days": 7,
            "service_level": alpha,
            "error_quantile": 0.5 + alpha + lead / 100,
            "status": "not_validated" if (segment, alpha) == ("smooth", 0.9) else state,
            "n_calibration_windows": 100,
        }
        for segment in ("smooth", "erratic", "intermittent", "lumpy", "all")
        for lead in (2, 7)
        for alpha, state in STATUS.items()
    ]
    return json.dumps({"dataset_hash": "benchmark0000", "entries": entries}).encode()


@pytest.fixture(scope="module")
def planned(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    url = f"sqlite:///{tmp_path_factory.mktemp('supply') / 'p.db'}"
    upgrade(url)
    factory = session_factory(make_engine(url))
    result = import_sales((RETAIL / "lines.csv").read_bytes(), **SALES_ARGS)
    batch.load_dataset(
        factory,
        result.panel,
        result.dataset_id,
        "retail",
        origin="import",
        metadata=result.metadata,
    )
    calibration = batch.import_calibration_bytes(factory, _calibration(), "calibration.json")
    items = (RETAIL / "items.csv").read_bytes()
    mapping = {"item_id": "StockCode", "name": "Description"}
    catalog.save(factory, "items", items, "items.csv", column_mapping=mapping)
    catalog.save(factory, "suppliers", (CATALOG / "suppliers.csv").read_bytes(), "suppliers.csv")
    # every term of the fixture except 22386's, so 22386 has no supplier terms
    all_terms = (CATALOG / "supplier_items.csv").read_text().splitlines(keepends=True)
    kept = "".join(line for line in all_terms if not line.startswith("22386,"))
    catalog.save(factory, "supplier-items", kept.encode(), "supplier_items.csv")
    # 82482: a 3-day lead time from SUP_B, so W = 3 + 7 = 10, which was not calibrated;
    # 22993: 2 days from SUP_B (W = 9, calibrated); 72760B: 20 days (W = 24, beyond every window)
    terms = b"item_id,supplier_id,pack_size,moq,unit_cost,lead_time_days,preferred\n"
    terms += b"82482,SUP_B,12,12,1.10,3,yes\n22993,SUP_B,6,6,1.20,2,yes\n"
    terms += b"72760B,SUP_A,1,0,4.50,20,yes\n"
    # 21212: two suppliers and neither preferred
    terms += b"21212,SUP_A,24,24,0.30,,no\n21212,SUP_B,24,0,0.32,,no\n"
    catalog.save(factory, "supplier-items", terms, "override.csv")
    catalog.save(
        factory,
        "open-orders",
        (CATALOG / "open_orders.csv").read_bytes(),
        "open_orders.csv",
        as_of_day=date(2011, 8, 30),
    )
    # undated counts in the file (22993) are from 2011-08-25: five days before the last sale
    catalog.save(
        factory,
        "stock-counts",
        (CATALOG / "stock_counts.csv").read_bytes(),
        "stock_counts.csv",
        as_of_day=date(2011, 8, 25),
    )
    forecast = batch.run_forecast(factory, result.dataset_id, PipelineConfig())
    runs = {
        level: batch.run_recommendations(
            factory, forecast, calibration, planner="supply", service_level=level
        )
        for level in (0.9, 0.95)
    }
    return {"factory": factory, "forecast": forecast, "runs": runs, "panel": result.panel}


def _lines(factory: sessionmaker[Session], run_id: str) -> dict[str, Recommendation]:
    with factory() as session:
        recs = session.scalars(
            select(Recommendation).where(Recommendation.model_run_id == run_id)
        ).all()
    return {r.series_id.rsplit(":", 1)[1]: r for r in recs}


def _run(factory: sessionmaker[Session], run_id: str) -> ModelRun:
    with factory() as session:
        run = session.get(ModelRun, run_id)
    assert run is not None and run.status == "succeeded", run and run.error
    return run


def test_forecasts_are_zero_on_the_closed_saturdays(planned: dict[str, Any]) -> None:
    with planned["factory"]() as session:
        rows = session.execute(
            select(Forecast.day, Forecast.mean).where(Forecast.model_run_id == planned["forecast"])
        ).all()
        run = session.get(ModelRun, planned["forecast"])
    saturdays = [mean for day, mean in rows if day.weekday() == 5]
    assert saturdays and set(saturdays) == {0.0}
    assert any(mean > 0 for day, mean in rows if day.weekday() != 5)
    assert run is not None and run.config["closed_weekdays"]["days"] == ["SAT"]


def test_each_line_follows_its_suppliers_terms(planned: dict[str, Any]) -> None:
    run = _run(planned["factory"], planned["runs"][0.95])
    lines = _lines(planned["factory"], run.id)
    assert run.config["planner"] == "supply"

    def skipped(reason: str) -> list[str]:
        return [s.rsplit(":", 1)[1] for s in run.metrics[reason]["series"]]

    assert skipped("lead_time_beyond_calibration") == ["72760B"]
    assert skipped("no_preferred_supplier") == ["21212"]
    assert skipped("no_supplier_terms") == ["22386"]
    assert set(lines) == {"20725", "22993", "82482"}
    for item, line in lines.items():
        b = line.breakdown
        assert line.planner == "supply" and line.service_level_bp == 9500
        steps = b["quantity_steps"]
        if line.order_quantity > 0:
            assert line.order_quantity >= (line.moq or 0)
            assert line.order_quantity % b["pack_size"] == 0
            assert steps["raw"] > 0
        assert line.order_quantity_raw == pytest.approx(
            max(b["order_up_to_level"] - b["inventory_position"], 0.0)
        )
        # safety stock in units of the calibrated window: q x sqrt(F_W' + 1)
        assert line.safety_stock == pytest.approx(
            b["error_quantile"] * math.sqrt(b["expected_demand_uncertainty_window"] + 1.0)
        )
        assert b["calibration_status"] == "transferred"  # calibrated on another dataset
        assert not b["uncertainty_validated"]
        if item == "20725":
            assert (line.lead_time_days, line.review_days) == (5, 4)  # SUP_A, MON,THU
        if item != "82482":
            assert b["uncertainty"] == "calibrated for W=9"
    borrowed = lines["82482"].breakdown
    assert (lines["82482"].lead_time_days, borrowed["review_days"]) == (3, 7)
    assert borrowed["uncertainty"] == "uncertainty borrowed from W=14, not validated"
    assert borrowed["uncertainty_window_days"] == 14
    assert "uncertainty borrowed from W=14, not validated" in borrowed["warnings"]
    assert (
        borrowed["expected_demand_uncertainty_window"]
        > borrowed["expected_demand_protection_window"]
    )


def test_stock_comes_from_counts_and_the_open_orders_snapshot(planned: dict[str, Any]) -> None:
    lines = _lines(planned["factory"], planned["runs"][0.95])
    first = lines["20725"]
    assert first.stock_count_id is not None and first.inventory_snapshot_id is None
    assert first.breakdown["stock_counted_on"] == "2011-08-30"  # the newer of its two counts
    assert first.breakdown["on_hand"] == 35.0
    assert first.breakdown["on_order"] == 40.0  # PO-1001
    assert first.open_orders_import_id is not None
    assert lines["82482"].breakdown["on_order"] == 12.0  # 24 ordered, 12 received
    assert lines["22993"].breakdown["on_order"] == 12.0  # PO-1002


def test_a_stale_count_is_rolled_forward_by_recorded_sales(planned: dict[str, Any]) -> None:
    line = _lines(planned["factory"], planned["runs"][0.95])["22993"].breakdown
    panel = planned["panel"]
    rows = panel[panel["id"].str.endswith(":22993") & (panel["date"] > "2011-08-25")]
    sold = float(rows["sales"].fillna(0).sum())
    assert sold > 0
    assert line["stock_counted_on"] == "2011-08-25"
    assert line["sold_since_count"] == pytest.approx(sold)
    assert line["on_hand"] == pytest.approx(max(18.0 - sold, 0.0))
    assert any(w.startswith("count of 2011-08-25 rolled forward 5 days") for w in line["warnings"])


def test_per_segment_status_is_kept_on_every_line(planned: dict[str, Any]) -> None:
    lines = _lines(planned["factory"], planned["runs"][0.9])
    assert lines
    for line in lines.values():
        b = line.breakdown
        expected = "not_validated" if b["calibration_segment"] == "smooth" else "validated"
        assert b["calibration_status_on_benchmark"] == expected
        assert line.calibration_status == "transferred"
        assert b["uncertainty_validated"] is False


def test_supplier_totals_are_checked_against_the_minimum(planned: dict[str, Any]) -> None:
    run = _run(planned["factory"], planned["runs"][0.95])
    lines = _lines(planned["factory"], run.id)
    orders = {o["supplier_id"]: o for o in run.metrics["supplier_orders"]}
    sup_a = [line for line in lines.values() if line.supplier_id == "SUP_A"]
    with_qty = [line for line in sup_a if line.order_quantity > 0]
    if with_qty:
        total = sum(line.order_value or 0 for line in with_qty)
        assert orders["SUP_A"]["total_value"] == pytest.approx(round(total, 2))
        assert orders["SUP_A"]["min_order_value"] == 150.0
        assert orders["SUP_A"]["shortfall"] == pytest.approx(round(max(150.0 - total, 0.0), 2))


def test_a_service_level_without_calibration_is_refused(planned: dict[str, Any]) -> None:
    with planned["factory"]() as session:
        forecast = session.get(ModelRun, planned["forecast"])
        calibration = session.scalars(
            select(ModelRun).where(ModelRun.kind == "calibration")
        ).first()
    assert forecast is not None and calibration is not None
    with pytest.raises(ValueError, match=r"no entries at service level 0\.80"):
        batch.run_recommendations(
            planned["factory"], forecast.id, calibration.id, planner="supply", service_level=0.8
        )
