"""Typed read helpers. Readers only ever see succeeded runs, which are complete by construction."""

from sqlalchemy import func, select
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
    """The newest snapshot per series (the current stock position)."""
    newest = select(
        InventorySnapshot.series_id, func.max(InventorySnapshot.id).label("id")
    ).group_by(InventorySnapshot.series_id)
    if series_ids is not None:
        newest = newest.where(InventorySnapshot.series_id.in_(series_ids))
    ids = [row.id for row in session.execute(newest)]
    snapshots = session.scalars(select(InventorySnapshot).where(InventorySnapshot.id.in_(ids)))
    return {snap.series_id: snap for snap in snapshots}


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
