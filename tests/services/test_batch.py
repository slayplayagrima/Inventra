"""Tests for the batch serving pipeline: load, calibrate, forecast, stock, recommend."""

import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from conftest import TinyM5
from inventra.data.pipeline import prepare
from inventra.db import repository
from inventra.db.migrate import upgrade
from inventra.db.models import (
    CalibrationEntry,
    DailySales,
    Dataset,
    Forecast,
    InventorySnapshot,
    ModelRun,
    Recommendation,
    SeriesFit,
)
from inventra.db.session import make_engine, session_factory
from inventra.evaluation.backtest import run_backtest
from inventra.evaluation.segments import segments_at_cutoff
from inventra.evaluation.splits import Fold
from inventra.inventory.policy import recommend
from inventra.models.kalman import make_kalman
from inventra.models.selection import ModelSelection
from inventra.services import batch

HASH = "tinyhash"
SEGMENTS = ("smooth", "erratic", "intermittent", "lumpy", "all")
STATUS = {0.8: "not_checked", 0.9: "validated", 0.95: "not_validated", 0.98: "not_checked"}


def calibration_payload(dataset_hash: str = HASH) -> dict[str, Any]:
    """A synthetic calibration export covering every segment, L in {2, 7} and four alphas."""
    entries = [
        {
            "model": "kalman_ll_s7",
            "segment": seg,
            "lead_time_days": lead,
            "review_days": 7,
            "window_days": lead + 7,
            "service_level": alpha,
            "error_quantile": 0.5 + alpha,
            "status": STATUS[alpha],
            "overall_coverage": alpha,
            "segment_coverage": alpha,
            "n_calibration_windows": 100,
        }
        for seg in SEGMENTS
        for lead in (2, 7)
        for alpha in STATUS
    ]
    return {"dataset_hash": dataset_hash, "source": "test", "rule": {}, "entries": entries}


@pytest.fixture
def factory(tmp_path: Path) -> sessionmaker[Session]:
    """A migrated, empty SQLite database."""
    url = f"sqlite:///{tmp_path / 'inventra.db'}"
    upgrade(url)
    return session_factory(make_engine(url))


@pytest.fixture
def loaded(
    factory: sessionmaker[Session], tiny_panel: pd.DataFrame, tmp_path: Path
) -> dict[str, Any]:
    """Database with the tiny panel loaded and a calibration run imported."""
    batch.load_dataset(factory, tiny_panel, HASH, "tiny")
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(calibration_payload()))
    return {"calibration": batch.import_calibration(factory, path, HASH), "path": path}


def _count(factory: sessionmaker[Session], table: Any, **where: Any) -> int:
    with factory() as session:
        query = select(func.count()).select_from(table)
        for key, value in where.items():
            query = query.where(getattr(table, key) == value)
        return int(session.scalar(query) or 0)


def test_load_is_complete_and_idempotent(
    factory: sessionmaker[Session], tiny_panel: pd.DataFrame
) -> None:
    """Loading stores the panel compactly once; loading the same dataset again is a no-op."""
    batch.load_dataset(factory, tiny_panel, HASH, "tiny")
    stored = _count(factory, DailySales)
    batch.load_dataset(factory, tiny_panel, HASH, "tiny")
    assert _count(factory, DailySales) == stored
    assert 0 < stored < len(tiny_panel)  # zero days are implied, not stored
    with factory() as session:
        back = batch.panel_from_db(session, HASH)
    assert len(back) == len(tiny_panel)
    source = tiny_panel.sort_values(["id", "d_num"]).reset_index(drop=True)
    assert np.array_equal(back["sales"].to_numpy(), source["sales"].to_numpy())
    np.testing.assert_allclose(back["sell_price"], source["sell_price"], equal_nan=True)


def test_calibration_statuses_are_stored_per_setting(
    factory: sessionmaker[Session], loaded: dict[str, Any]
) -> None:
    """Each (segment, L, alpha) keeps its own status; unsupported settings simply do not exist."""
    with factory() as session:
        entries = repository.calibration_entries(session, loaded["calibration"], "kalman_ll_s7")
    assert len(entries) == len(SEGMENTS) * 2 * 4
    assert {(e.service_level_bp, e.status) for e in entries} == {
        (batch.to_bp(alpha), status) for alpha, status in STATUS.items()
    }
    assert not any(e.lead_time_days == 5 for e in entries)


def test_calibration_for_another_dataset_fails_cleanly(
    factory: sessionmaker[Session], loaded: dict[str, Any], tmp_path: Path
) -> None:
    """A mismatched export is refused, recorded as a failed run, and writes no entries."""
    path = tmp_path / "other.json"
    path.write_text(json.dumps(calibration_payload("other")))
    before = _count(factory, CalibrationEntry)
    with pytest.raises(ValueError, match="different dataset"):
        batch.import_calibration(factory, path, HASH)
    assert _count(factory, CalibrationEntry) == before
    assert _count(factory, ModelRun, kind="calibration", status="failed") == 1


def _cutoff(panel: pd.DataFrame, d_num: int) -> date:
    return pd.Timestamp(panel.loc[panel["d_num"] == d_num, "date"].iloc[0]).date()


def test_forecast_matches_the_backtest_forecaster(
    factory: sessionmaker[Session],
    loaded: dict[str, Any],
    tiny_panel: pd.DataFrame,
    tiny_m5: TinyM5,
) -> None:
    """Parity: stored forecasts equal the harness's Kalman forecasts at the same cutoff."""
    run_id = batch.run_forecast(factory, HASH, tiny_m5.config, cutoff=_cutoff(tiny_panel, 112))
    expected = run_backtest(
        tiny_panel,
        [make_kalman("ll_s7")],
        tiny_m5.config,
        folds=[Fold("x", "test", 112)],
        quantiles=(),
    ).predictions.sort_values(["id", "d_num"])
    with factory() as session:
        stored = pd.DataFrame(
            session.execute(
                select(Forecast.series_id, Forecast.h, Forecast.mean).where(
                    Forecast.model_run_id == run_id
                )
            ).all(),
            columns=["id", "h", "mean"],
        ).sort_values(["id", "h"])
        run = session.get(ModelRun, run_id)
    np.testing.assert_allclose(stored["mean"].to_numpy(), expected["point"].to_numpy(), rtol=1e-10)
    assert (
        run is not None and run.status == "succeeded" and run.cutoff_day == _cutoff(tiny_panel, 112)
    )
    assert run.dataset_id == HASH and run.code_version and run.config["variant"] == "ll_s7"


def test_forecast_uses_only_history_up_to_the_cutoff(
    factory: sessionmaker[Session],
    loaded: dict[str, Any],
    tiny_panel: pd.DataFrame,
    tiny_m5: TinyM5,
) -> None:
    """Segments are computed at the cutoff, and every forecast day is after it."""
    cutoff = _cutoff(tiny_panel, 112)
    run_id = batch.run_forecast(factory, HASH, tiny_m5.config, cutoff=cutoff)
    expected = segments_at_cutoff(tiny_panel[tiny_panel["d_num"] <= 112], 112).set_index("id")[
        "segment"
    ]
    with factory() as session:
        fits = {
            f.series_id: f.segment
            for f in session.scalars(select(SeriesFit).where(SeriesFit.model_run_id == run_id))
        }
        first_day = session.scalar(
            select(func.min(Forecast.day)).where(Forecast.model_run_id == run_id)
        )
    assert fits == {str(k): str(v) for k, v in expected.items()}
    assert first_day is not None and first_day > cutoff


def test_failed_run_leaves_no_partial_output(
    factory: sessionmaker[Session],
    loaded: dict[str, Any],
    tiny_m5: TinyM5,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Atomicity: a failure while writing forecasts leaves no run rows, only a failed record."""
    real_insert = batch.insert

    def failing_insert(table: Any) -> Any:
        if table is Forecast:
            raise RuntimeError("disk full")
        return real_insert(table)

    monkeypatch.setattr(batch, "insert", failing_insert)
    with pytest.raises(RuntimeError, match="disk full"):
        batch.run_forecast(factory, HASH, tiny_m5.config)
    assert _count(factory, ModelRun, kind="forecast", status="succeeded") == 0
    assert _count(factory, SeriesFit) == 0 and _count(factory, Forecast) == 0
    with factory() as session:
        failed = session.scalars(select(ModelRun).where(ModelRun.status == "failed")).one()
        assert "disk full" in (failed.error or "")
        assert repository.latest_run(session, "forecast") is None


def test_demo_stock_is_deterministic_and_labelled(
    factory: sessionmaker[Session], loaded: dict[str, Any], tiny_panel: pd.DataFrame
) -> None:
    """Demo stock is 7 days of the last 28 days' mean sales, labelled, and written once per day."""
    written = batch.seed_demo_stock(factory, HASH)
    assert written == tiny_panel["id"].nunique()
    assert batch.seed_demo_stock(factory, HASH) == 0
    last = tiny_panel["date"].max()
    recent = tiny_panel[tiny_panel["date"] > last - pd.Timedelta(days=28)]
    expected = (recent.groupby(recent["id"].astype(str))["sales"].mean() * 7).round()
    with factory() as session:
        stock = repository.current_inventory(session)
    assert all(
        s.source == "demo-simulated" and "not a real count" in s.note for s in stock.values()
    )
    assert {k: v.on_hand for k, v in stock.items()} == expected.to_dict()


def test_recommendations_cover_supported_settings_with_parity(
    factory: sessionmaker[Session], loaded: dict[str, Any], tiny_m5: TinyM5
) -> None:
    """One recommendation per series and supported setting, equal to the policy function."""
    forecast_run = batch.run_forecast(factory, HASH, tiny_m5.config)
    batch.seed_demo_stock(factory, HASH)
    rec_run = batch.run_recommendations(factory, forecast_run, loaded["calibration"])
    with factory() as session:
        recs = repository.recommendations(session, rec_run)
        run = session.get(ModelRun, rec_run)
        sample = recs[0]
        path = [f.mean for f in repository.forecasts(session, forecast_run, sample.series_id)]
        snap = session.get(InventorySnapshot, sample.inventory_snapshot_id)
        entry = session.get(CalibrationEntry, sample.calibration_entry_id)
    n_series = _count(factory, SeriesFit, model_run_id=forecast_run)
    assert len(recs) == n_series * 2 * 4
    assert run is not None and run.parent_forecast_run_id == forecast_run
    assert run.parent_calibration_run_id == loaded["calibration"]
    assert snap is not None and entry is not None
    expected = recommend(
        series_id=sample.series_id,
        model="kalman_ll_s7",
        segment=sample.segment,
        daily_forecast=np.array(path),
        error_quantile=entry.error_quantile,
        validated=entry.status == "validated",
        on_hand=snap.on_hand,
        on_order=snap.on_order,
        lead_time=entry.lead_time_days,
        review=7,
        service_level=entry.service_level_bp / 10_000,
    )
    assert sample.order_quantity == expected.order_quantity
    assert sample.safety_stock == pytest.approx(expected.safety_stock)
    by_status = {r.calibration_status: r.breakdown["warnings"] for r in recs}
    assert by_status["validated"] == []
    assert "not validated" in by_status["not_validated"][0]
    assert "not checked" in by_status["not_checked"][0]


def test_recommendations_require_stock(
    factory: sessionmaker[Session], loaded: dict[str, Any], tiny_m5: TinyM5
) -> None:
    """Without stock positions the run fails cleanly and writes no recommendations."""
    forecast_run = batch.run_forecast(factory, HASH, tiny_m5.config)
    with pytest.raises(ValueError, match="stock position"):
        batch.run_recommendations(factory, forecast_run, loaded["calibration"])
    assert _count(factory, Recommendation) == 0
    assert _count(factory, ModelRun, kind="recommendation", status="failed") == 1


def test_cli_runs_the_whole_pipeline(
    tiny_m5: TinyM5, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`inventra-batch all` migrates, loads, calibrates, forecasts, stocks and recommends."""
    result = prepare(tiny_m5.settings, tiny_m5.config.model_copy(update={"n_series": 100}))
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps(calibration_payload(result.dataset_hash)))
    url = f"sqlite:///{tmp_path / 'cli.db'}"
    code = batch.main(
        [
            "--database-url",
            url,
            "all",
            "--panel",
            str(result.panel_path),
            "--calibration",
            str(calibration),
        ]
    )
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    factory = session_factory(make_engine(url))
    with factory() as session:
        kinds = sorted(r.kind for r in session.scalars(select(ModelRun)))
    assert kinds == ["calibration", "forecast", "recommendation"]
    assert summary["demo_stock_rows"] > 0


def _with_missing_days(panel: pd.DataFrame) -> pd.DataFrame:
    """The tiny panel with a 10-day item gap in the middle of the first series."""
    out = panel.copy()
    out["sales"] = out["sales"].astype("float64")
    out["day_status"] = "observed"
    first = out["id"].astype(str).iloc[0]
    gap = (out["id"].astype(str) == first) & out["d_num"].between(60, 69)
    out.loc[gap, "sales"] = np.nan
    out.loc[gap, "day_status"] = "item_gap"
    return out


def test_missing_days_are_stored_as_null_and_read_back_as_nan(
    factory: sessionmaker[Session], tiny_panel: pd.DataFrame
) -> None:
    """Missing days are never zero-filled: NULL units in the database, NaN in the panel."""
    panel = _with_missing_days(tiny_panel)
    batch.load_dataset(factory, panel, HASH, "tiny")
    with factory() as session:
        back = batch.panel_from_db(session, HASH)
        assert batch.has_missing_days(session, HASH)
    assert _count(factory, DailySales, day_status="item_gap") == 10
    assert int(back["sales"].isna().sum()) == 10
    assert set(back.loc[back["sales"].isna(), "day_status"]) == {"item_gap"}


def test_forecast_masks_missing_days_and_refuses_lightgbm(
    factory: sessionmaker[Session], tiny_panel: pd.DataFrame, tiny_m5: TinyM5
) -> None:
    """Kalman skips missing days (finite forecasts); LightGBM is refused for such datasets."""
    batch.load_dataset(factory, _with_missing_days(tiny_panel), HASH, "tiny")
    run_id = batch.run_forecast(factory, HASH, tiny_m5.config)
    with factory() as session:
        means = session.scalars(select(Forecast.mean).where(Forecast.model_run_id == run_id)).all()
        run = session.get(ModelRun, run_id)
    assert means and np.isfinite(means).all()
    assert run is not None and run.metrics["gap_day_share"] > 0
    with pytest.raises(ValueError, match="LightGBM is not supported"):
        batch.run_forecast(
            factory, HASH, tiny_m5.config, selection=ModelSelection(lightgbm_for_smooth=True)
        )


def _manual_stock(factory: sessionmaker[Session], series_id: str, as_of: date) -> None:
    with factory() as session, session.begin():
        session.add(
            InventorySnapshot(
                series_id=series_id,
                on_hand=3.0,
                on_order=0.0,
                source="manual",
                as_of_day=as_of,
                note="test count",
                created_at=batch._now(),
            )
        )


def test_a_real_count_beats_demo_stock(
    factory: sessionmaker[Session], loaded: dict[str, Any], tiny_panel: pd.DataFrame
) -> None:
    """A manual count wins over demo stock even when the demo row is newer or later-dated."""
    series = sorted(tiny_panel["id"].astype(str).unique())
    _manual_stock(factory, series[0], date(2000, 1, 1))
    written = batch.seed_demo_stock(factory, HASH)
    assert written == len(series) - 1
    with factory() as session:
        stock = repository.current_inventory(session)
    assert stock[series[0]].source == "manual"
    assert stock[series[1]].source == "demo-simulated"


def test_series_without_stock_or_history_are_listed_not_recommended(
    factory: sessionmaker[Session],
    loaded: dict[str, Any],
    tiny_panel: pd.DataFrame,
    tiny_m5: TinyM5,
) -> None:
    """Partial stock is fine; series lacking stock or observed history are listed instead."""
    series = sorted(tiny_panel["id"].astype(str).unique())
    forecast_run = batch.run_forecast(factory, HASH, tiny_m5.config)
    for series_id in series[:2]:
        _manual_stock(factory, series_id, date(2016, 1, 1))
    rec_run = batch.run_recommendations(factory, forecast_run, loaded["calibration"])
    with factory() as session:
        recs = repository.recommendations(session, rec_run)
        run = session.get(ModelRun, rec_run)
    assert {r.series_id for r in recs} == set(series[:2])
    assert run is not None and run.metrics["no_stock_position"]["count"] == len(series) - 2
    strict = batch.run_recommendations(
        factory, forecast_run, loaded["calibration"], min_observed_days=10**6
    )
    with factory() as session:
        assert repository.recommendations(session, strict) == []
        strict_run = session.get(ModelRun, strict)
    assert strict_run is not None
    assert strict_run.metrics["insufficient_history"]["count"] == len(series)


def test_calibration_from_another_dataset_is_labelled_transferred(
    factory: sessionmaker[Session],
    tiny_panel: pd.DataFrame,
    tiny_m5: TinyM5,
    tmp_path: Path,
) -> None:
    """Benchmark calibration applied to other data is "transferred", keeping the original status."""
    batch.load_dataset(factory, tiny_panel, HASH, "tiny")
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps(calibration_payload("benchmarkhash")))
    calibration = batch.import_calibration(factory, path)
    forecast_run = batch.run_forecast(factory, HASH, tiny_m5.config)
    batch.seed_demo_stock(factory, HASH)
    rec_run = batch.run_recommendations(factory, forecast_run, calibration)
    with factory() as session:
        recs = repository.recommendations(session, rec_run)
        reference = session.get(Dataset, "benchmarkhash")
        cal_run = session.get(ModelRun, calibration)
    assert reference is not None and reference.origin == "calibration-reference"
    assert cal_run is not None and len(cal_run.config["source_sha256"]) == 64
    assert {r.calibration_status for r in recs} == {"transferred"}
    assert all("not validated on this dataset" in r.breakdown["warnings"][0] for r in recs)
    assert {r.breakdown["calibration_status_on_benchmark"] for r in recs} == set(STATUS.values())


def test_invalid_calibration_payload_is_refused(
    factory: sessionmaker[Session], loaded: dict[str, Any], tmp_path: Path
) -> None:
    """Malformed exports fail validation inside the guard and are recorded as failed runs."""
    payload = calibration_payload()
    payload["entries"][0]["service_level"] = 1.5
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload))
    before = _count(factory, CalibrationEntry)
    with pytest.raises(ValidationError):
        batch.import_calibration(factory, path, HASH)
    assert _count(factory, CalibrationEntry) == before
    assert _count(factory, ModelRun, kind="calibration", status="failed") == 1
