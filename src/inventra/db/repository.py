"""Typed read helpers. Readers only ever see succeeded runs, which are complete by construction."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from inventra.db.models import (
    CalibrationEntry,
    Forecast,
    InventorySnapshot,
    ModelRun,
    Recommendation,
)


def latest_run(session: Session, kind: str, dataset_id: str | None = None) -> ModelRun | None:
    """Newest succeeded run of a kind (optionally for one dataset)."""
    query = select(ModelRun).where(ModelRun.kind == kind, ModelRun.status == "succeeded")
    if dataset_id is not None:
        query = query.where(ModelRun.dataset_id == dataset_id)
    return session.scalars(query.order_by(ModelRun.finished_at.desc(), ModelRun.id.desc())).first()


def forecasts(session: Session, run_id: str, series_id: str) -> list[Forecast]:
    """A series' forecast path from one run, ordered by horizon."""
    query = select(Forecast).where(Forecast.model_run_id == run_id, Forecast.series_id == series_id)
    return list(session.scalars(query.order_by(Forecast.h)))


def current_inventory(
    session: Session, series_ids: list[str] | None = None
) -> dict[str, InventorySnapshot]:
    """The current stock position per series.

    A real count (any source other than "demo-simulated") always beats demo stock, whatever
    their order. Among snapshots of the same kind, the latest `as_of_day` wins, then the newest
    row.
    """
    query = select(InventorySnapshot)
    if series_ids is not None:
        query = query.where(InventorySnapshot.series_id.in_(series_ids))
    best: dict[str, InventorySnapshot] = {}
    for snap in session.scalars(query):
        key = (snap.source != "demo-simulated", snap.as_of_day, snap.id)
        current = best.get(snap.series_id)
        if current is None or key > (
            current.source != "demo-simulated",
            current.as_of_day,
            current.id,
        ):
            best[snap.series_id] = snap
    return best


def calibration_entries(session: Session, run_id: str, model: str) -> list[CalibrationEntry]:
    """Supported (segment, lead time, service level) entries for a model in a calibration run."""
    query = select(CalibrationEntry).where(
        CalibrationEntry.model_run_id == run_id, CalibrationEntry.model == model
    )
    return list(session.scalars(query))


def recommendations(
    session: Session, run_id: str, series_id: str | None = None
) -> list[Recommendation]:
    """Stored recommendations from one recommendation run."""
    query = select(Recommendation).where(Recommendation.model_run_id == run_id)
    if series_id is not None:
        query = query.where(Recommendation.series_id == series_id)
    return list(session.scalars(query))
