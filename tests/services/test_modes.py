"""Modes M0/M1/M2 and the stock check on the real Online Retail II extract.

Supplier terms give W = 9 (SUP_A: 5-day lead time, MON,THU orders) and W = 17 (SUP_B: 10 days,
weekly). The calibrations are hand-written format-2 test exports (see `retail_support`), one
measured on another dataset (transferred) and one declared for this dataset, and the
monitoring run below is a hand-written test record; none of them is a measured result.
"""

import json
import uuid
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
import retail_support as rs
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from inventra.config import PipelineConfig
from inventra.db.models import CalibrationEntry, ModelRun, Recommendation
from inventra.db.session import transaction
from inventra.services import batch, catalog, exports

ITEMS = (
    b"item_id,name,min_stock,max_stock\n"
    b"20725,LUNCH BAG RED RETROSPOT,,\n"
    b"21212,PACK OF 72 RETROSPOT CAKE CASES,,\n"
    b"22386,JUMBO BAG PINK POLKADOT,,\n"
    b"22993,SET OF 4 PANTRY JELLY MOULDS,10,40\n"
    b"72760B,VINTAGE CREAM 3 BASKET CAKE STAND,,\n"
    b"82482,WOODEN PICTURE FRAME WHITE FINISH,,\n"
)


@pytest.fixture(scope="module")
def shop(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    factory = rs.database(tmp_path_factory.mktemp("modes") / "m.db")
    dataset = rs.load_sales(factory)
    rs.load_catalog(factory, items=ITEMS)
    # an earlier count of 21212 far above what the later count and the sales since explain
    catalog.save(
        factory,
        "stock-counts",
        b"store_id,item_id,on_hand,counted_on\nUK_ONLINE,21212,1000,2011-08-20\n",
        "earlier.csv",
    )
    forecast = batch.run_forecast(factory, dataset, PipelineConfig())
    # transferred: W 7..14 only, so SUP_B's W = 17 is beyond calibration
    transferred = batch.import_calibration_bytes(
        factory, rs.calibration(windows=range(7, 15)), "benchmark.json"
    )
    own = batch.import_calibration_bytes(
        factory, rs.calibration(dataset, status="validated"), "own.json", dataset
    )
    return {
        "factory": factory,
        "dataset": dataset,
        "forecast": forecast,
        "transferred": transferred,
        "own": own,
    }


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


def test_transferred_uncertainty_is_m1_and_beyond_calibration_falls_back_to_min_max(
    shop: dict[str, Any],
) -> None:
    f = shop["factory"]
    run_id = batch.run_recommendations(
        f, shop["forecast"], shop["transferred"], planner="supply", service_level=0.9
    )
    run, lines = _run(f, run_id), _lines(f, run_id)
    # SUP_A items (W = 9, interpolated in the test export) are provisional
    for item in ("20725", "21212", "22386", "72760B"):
        assert lines[item].mode == "M1"
        assert (
            lines[item].breakdown["uncertainty"]
            == "interpolated for W=9 between calibrated windows"
        )
        assert lines[item].calibration_status == "transferred"
    # SUP_B's W = 17 is beyond the transferred windows: 22993 has a min/max rule, 82482 has not
    m0 = lines["22993"]
    assert m0.mode == "M0" and m0.calibration_entry_id is None
    assert m0.safety_stock == 0.0 and m0.order_up_to_level == 40.0
    assert m0.calibration_status == "rule_based"
    b = m0.breakdown
    expected_raw = 40.0 - b["inventory_position"] if b["inventory_position"] <= 10 else 0.0
    assert m0.order_quantity_raw == pytest.approx(max(expected_raw, 0.0))
    assert any(w.startswith("rule-based: the shop's own min/max stock") for w in b["warnings"])
    assert "82482" not in lines
    assert run.metrics["lead_time_beyond_calibration"]["series"][0].endswith(":82482")
    assert run.metrics["mode_counts"] == {"M1": 4, "M0": 1}


def test_a_count_that_sales_do_not_explain_gives_no_quantity(shop: dict[str, Any]) -> None:
    f = shop["factory"]
    run_id = batch.run_recommendations(
        f, shop["forecast"], shop["transferred"], planner="supply", service_level=0.9
    )
    line = _lines(f, run_id)["21212"]
    assert line.stock_check == "count_mismatch"
    assert line.order_quantity == 0.0 and line.order_value is None
    b = line.breakdown
    assert b["quantity_if_stock_is_right"] == b["quantity_steps"]["order_quantity"]
    assert any(w.startswith("count this item: the count of 2011-08-20") for w in b["warnings"])
    with f() as session:
        csv_text = exports.order_list_csv(session, run_id, None, 9000)
    row = next(r for r in csv_text.splitlines() if ",21212," in r)
    assert ",count this item," in row and row.endswith(",M1,count_mismatch")
    # 20725 too: 52 counted on 23 Aug, more than that sold since and nothing received, but 35
    # counted on 30 Aug; the other counts have no earlier count to disagree with
    checks = {k: r.stock_check for k, r in _lines(f, run_id).items()}
    assert checks.pop("20725") == "count_mismatch"
    assert set(checks.values()) == {"count_mismatch", "ok"}
    assert [k for k, v in checks.items() if v != "ok"] == ["21212"]


def test_quantities_received_between_two_counts_are_added(tmp_path: Path) -> None:
    """Receipts on the open-orders snapshot dated between the counts enter the check."""
    f = rs.database(tmp_path / "r.db")
    dataset = rs.load_sales(f)
    rs.load_catalog(f)
    # 82482: 400 counted on 10 Aug; PO-0990 (12 received, expected 20 Aug) lies between this
    # and the 30 Aug count of 7
    catalog.save(
        f,
        "stock-counts",
        b"store_id,item_id,on_hand,counted_on\nUK_ONLINE,82482,400,2011-08-10\n",
        "earlier.csv",
    )
    calibration = batch.import_calibration_bytes(f, rs.calibration(), "benchmark.json")
    forecast = batch.run_forecast(f, dataset, PipelineConfig())
    lines = _lines(
        f,
        batch.run_recommendations(f, forecast, calibration, planner="supply", service_level=0.9),
    )
    b = lines["82482"].breakdown
    assert b["received_since_previous_count"] == 12.0
    assert lines["82482"].stock_check == "count_mismatch"
    assert "plus 12 received since" in b["stock_check_detail"]


def test_uncertainty_validated_on_this_dataset_is_m2_until_monitoring_demotes_it(
    shop: dict[str, Any],
) -> None:
    f = shop["factory"]
    run_id = batch.run_recommendations(
        f, shop["forecast"], shop["own"], planner="supply", service_level=0.95
    )
    lines = _lines(f, run_id)
    assert {r.mode for r in lines.values()} == {"M2"}
    assert all(r.calibration_status == "validated" for r in lines.values())
    first = lines["20725"]
    segment, window = (
        first.breakdown["calibration_segment"],
        first.breakdown["uncertainty_window_days"],
    )
    # a hand-written monitoring record that demotes that one cell
    monitoring_id = str(uuid.uuid4())
    now = datetime.now(UTC)
    with transaction(f) as session:
        session.add(
            ModelRun(
                id=monitoring_id,
                kind="monitoring",
                status="succeeded",
                model="kalman_ll_s7",
                dataset_id=shop["dataset"],
                cutoff_day=date(2011, 8, 30),
                code_version="test",
                config={},
                metrics={
                    "demoted": [
                        {"segment": segment, "window_days": window, "service_level_bp": 9500}
                    ]
                },
                started_at=now,
                finished_at=now,
            )
        )
    again = _lines(
        f,
        batch.run_recommendations(
            f,
            shop["forecast"],
            shop["own"],
            planner="supply",
            service_level=0.95,
            monitoring_run_id=monitoring_id,
        ),
    )
    demoted = [
        r
        for r in again.values()
        if (r.breakdown["calibration_segment"], r.breakdown["uncertainty_window_days"])
        == (segment, window)
    ]
    assert demoted and {r.mode for r in demoted} == {"M1"}
    assert any("taken out of M2 by monitoring run" in w for w in demoted[0].breakdown["warnings"])
    kept = [r for r in again.values() if r not in demoted]
    assert {r.mode for r in kept} <= {"M2"}


def test_runs_from_another_dataset_or_kind_are_refused(shop: dict[str, Any]) -> None:
    f = shop["factory"]
    with pytest.raises(ValueError, match="a succeeded validation run is required"):
        batch.run_recommendations(
            f,
            shop["forecast"],
            shop["transferred"],
            planner="supply",
            service_level=0.9,
            validation_run_id=shop["transferred"],
        )
    with pytest.raises(ValueError, match="supply planner only"):
        batch.run_recommendations(f, shop["forecast"], shop["transferred"], monitoring_run_id="x")


def test_the_items_file_checks_min_and_max(tmp_path: Path) -> None:
    f = rs.database(tmp_path / "i.db")
    for body, message in (
        (b"item_id,name,min_stock,max_stock\nA,a,5,\n", "go together"),
        (b"item_id,name,min_stock,max_stock\nA,a,9,4\n", "at least min_stock"),
        (b"item_id,name,min_stock,max_stock\nA,a,0,0\n", "above 0"),
        (b"item_id,name,min_stock,max_stock\nA,a,-1,4\n", "min_stock must be a number >= 0"),
    ):
        with pytest.raises(Exception, match=message):
            catalog.save(f, "items", body, "items.csv")
    catalog.save(f, "items", b"item_id,name,min_stock,max_stock\nA,a,2,8\n", "items.csv")
    # a later file without the columns leaves the rule as it was
    catalog.save(f, "items", b"item_id,name\nA,renamed\n", "items.csv")
    with f() as session:
        assert catalog.min_max_rules(session) == {"A": (2.0, 8.0)}


def test_calibration_imports_check_the_window(tmp_path: Path) -> None:
    f = rs.database(tmp_path / "c.db")
    payload = json.loads(rs.calibration(windows=range(7, 9)))
    payload["entries"][0]["window_days"] = 99
    with pytest.raises(ValueError, match="window_days that differ from L \\+ R"):
        batch.import_calibration_bytes(f, json.dumps(payload).encode(), "bad.json")
    # a format-1 entry (no window_days) is an anchor at W = L + R
    old = {
        "dataset_hash": "benchmark0000",
        "entries": [
            {
                "model": "kalman_ll_s7",
                "segment": "all",
                "lead_time_days": 2,
                "review_days": 7,
                "service_level": 0.9,
                "error_quantile": 1.2,
                "status": "validated",
                "n_calibration_windows": 10,
            }
        ],
    }
    run_id = batch.import_calibration_bytes(f, json.dumps(old).encode(), "v1.json")
    with f() as session:
        entry = session.scalars(
            select(CalibrationEntry).where(CalibrationEntry.model_run_id == run_id)
        ).one()
        run = session.get(ModelRun, run_id)
    assert (entry.window_days, entry.kind, entry.n_origins) == (9, "anchor", None)
    assert run is not None and run.config["format_version"] == 1
