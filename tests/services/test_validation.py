"""The validation job on the real Online Retail II extract (six items, May to August 2011).

The extract is far too small to validate anything: the job must say which gates failed rather
than pass. Nothing here is tuned to make a gate pass.
"""

from typing import Any

import pytest
import retail_support as rs
from sqlalchemy import select

from inventra.config import PipelineConfig
from inventra.db.models import CalibrationEntry, ModelRun, Recommendation
from inventra.services import batch, validation


def test_weekly_origins_end_a_week_before_the_last_day() -> None:
    assert validation.origins(1, 120, 56) == [57, 64, 71, 78, 85, 92, 99, 106, 113]
    many = validation.origins(1, 2000, 56)
    assert len(many) == validation.MAX_ORIGINS and many[-1] == 1993


@pytest.fixture(scope="module")
def validated(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    factory = rs.database(tmp_path_factory.mktemp("validation") / "v.db")
    dataset = rs.load_sales(factory)
    rs.load_catalog(factory)
    run_id = validation.run_validation(factory, dataset, PipelineConfig())
    with factory() as session:
        run = session.get(ModelRun, run_id)
        entries = session.scalars(
            select(CalibrationEntry).where(CalibrationEntry.model_run_id == run_id)
        ).all()
    return {"factory": factory, "dataset": dataset, "run": run, "entries": entries}


def test_the_extract_fails_the_gates_and_says_why(validated: dict[str, Any]) -> None:
    run = validated["run"]
    assert run is not None and run.status == "succeeded" and run.kind == "validation"
    m = run.metrics
    assert m["n_origins"]["calibration"] < validation.MIN_ORIGINS
    assert m["n_validated_cells"] == 0
    assert m["status_counts"]["validated"] == 0
    reasons = {r for check in m["checks"] for r in check["reasons"]}
    assert any("calibration origins, fewer than 8" in r for r in reasons)
    assert any("test windows, fewer than 200" in r for r in reasons)
    # the references are scored on the same windows
    assert m["window_mae"] and {"forecast", "naive", "seasonal_naive"} <= set(m["window_mae"][0])
    entries = validated["entries"]
    assert entries and {e.status for e in entries} <= {"not_validated", "not_checked"}
    assert all(e.window_days == e.lead_time_days + e.review_days for e in entries)


def test_a_failed_validation_gives_no_m2_line(validated: dict[str, Any]) -> None:
    f = validated["factory"]
    calibration = batch.import_calibration_bytes(f, rs.calibration(), "benchmark.json")
    forecast = batch.run_forecast(f, validated["dataset"], PipelineConfig())
    run_id = batch.run_recommendations(
        f,
        forecast,
        calibration,
        planner="supply",
        service_level=0.9,
        validation_run_id=validated["run"].id,
    )
    with f() as session:
        run = session.get(ModelRun, run_id)
        lines = session.scalars(
            select(Recommendation).where(Recommendation.model_run_id == run_id)
        ).all()
    assert run is not None and run.metrics["validation_run"] == validated["run"].id
    assert lines and {r.mode for r in lines} == {"M1"}
    assert {r.breakdown["uncertainty_source"] for r in lines} == {"calibration run"}


def test_too_short_a_history_is_refused(tmp_path_factory: pytest.TempPathFactory) -> None:
    factory = rs.database(tmp_path_factory.mktemp("short") / "s.db")
    dataset = rs.load_sales(factory, until="2011-06-15")
    with pytest.raises(ValueError, match="not enough history for validation"):
        validation.run_validation(factory, dataset, PipelineConfig())
    with factory() as session:
        failed = session.scalars(select(ModelRun).where(ModelRun.kind == "validation")).one()
    assert failed.status == "failed"
