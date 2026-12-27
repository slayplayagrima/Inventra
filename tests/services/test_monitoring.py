"""Monitoring on the real Online Retail II extract: lines planned on the sales up to 31 July 2011
are scored against the full extract, which runs to 30 August 2011."""

from typing import Any

import pytest
import retail_support as rs
from sqlalchemy import select

from inventra.config import PipelineConfig
from inventra.db.models import ModelRun, Recommendation, Series
from inventra.services import batch, monitoring


@pytest.fixture(scope="module")
def monitored(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    factory = rs.database(tmp_path_factory.mktemp("monitoring") / "m.db")
    earlier = rs.load_sales(factory, until="2011-08-01")
    rs.load_catalog(factory)
    calibration = batch.import_calibration_bytes(factory, rs.calibration(), "benchmark.json")
    forecast = batch.run_forecast(factory, earlier, PipelineConfig())
    planned = batch.run_recommendations(
        factory, forecast, calibration, planner="supply", service_level=0.9
    )
    later = rs.load_sales(factory)
    run_id = monitoring.run_monitoring(factory, later)
    with factory() as session:
        run = session.get(ModelRun, run_id)
        lines = session.scalars(
            select(Recommendation).where(Recommendation.model_run_id == planned)
        ).all()
    return {"factory": factory, "later": later, "planned": planned, "run": run, "lines": lines}


def test_lines_are_scored_on_the_sales_that_came_in_later(monitored: dict[str, Any]) -> None:
    run = monitored["run"]
    assert run is not None and run.status == "succeeded" and run.kind == "monitoring"
    assert run.config["recommendation_run_ids"] == [monitored["planned"]]
    m = run.metrics
    assert m["counts"]["scored"] == len(monitored["lines"]) > 0
    factory = monitored["factory"]
    with factory() as session:
        panel = batch.panel_from_db(session, monitored["later"])
        keys = dict(session.execute(select(Series.id, Series.product_id)).all())
    for scored in m["lines"]:
        line = next(r for r in monitored["lines"] if r.series_id == scored["series_id"])
        window = line.breakdown["protection_window_days"]
        days = panel[
            (panel["item_id"] == keys[line.series_id])
            & (panel["date"] > "2011-07-31")
            & (panel["date"] <= f"2011-08-{window:02d}")
        ]
        actual = float(days["sales"].fillna(0).sum())
        assert scored["actual"] == pytest.approx(actual)
        assert scored["covered"] == (actual <= line.order_up_to_level)


def test_too_few_lines_never_demote_a_cell(monitored: dict[str, Any]) -> None:
    m = monitored["run"].metrics
    assert m["cells"] and all(c["n_scored"] < monitoring.MIN_SCORED for c in m["cells"])
    assert not any(c["outside_tolerance"] for c in m["cells"])
    assert m["demoted"] == []


def test_lines_whose_window_is_not_over_are_not_scored(monitored: dict[str, Any]) -> None:
    factory = monitored["factory"]
    # the run made on the full extract has no later sales yet
    with factory() as session:
        calibration = session.scalars(select(ModelRun).where(ModelRun.kind == "calibration")).one()
    forecast = batch.run_forecast(factory, monitored["later"], PipelineConfig())
    latest = batch.run_recommendations(
        factory, forecast, calibration.id, planner="supply", service_level=0.9
    )
    run_id = monitoring.run_monitoring(factory, monitored["later"], [latest])
    with factory() as session:
        run = session.get(ModelRun, run_id)
    assert run is not None and run.metrics["counts"]["scored"] == 0
    assert run.metrics["counts"]["not_due"] > 0
