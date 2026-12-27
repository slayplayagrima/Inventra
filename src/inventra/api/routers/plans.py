"""JSON views of a recommendation run for the web app: the order list and one series."""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status

from inventra.api.deps import SessionDep
from inventra.api.schemas import PlanLinesOut, SeriesDetailOut
from inventra.services import exports, views
from inventra.services.batch import to_bp

router = APIRouter(prefix="/api/v1/runs", tags=["plans"])


@router.get("/{run_id}/lines")
def plan_lines(
    run_id: str,
    session: SessionDep,
    service_level: Annotated[
        float | None, Query(gt=0.0, lt=1.0, description="default 0.95 when stored")
    ] = None,
    lead_time_days: Annotated[
        int | None, Query(ge=0, le=365, description="grid runs only (default 7)")
    ] = None,
) -> PlanLinesOut:
    """The order list of one setting (the rows of orders.csv, with every skipped series and
    its reason), plus the settings the run stores."""
    try:
        body = views.plan_lines(
            session,
            run_id,
            lead_time_days,
            None if service_level is None else to_bp(service_level),
        )
    except exports.ExportError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    return PlanLinesOut.model_validate(body)


@router.get("/{run_id}/series/{series_id}")
def series_detail(
    run_id: str,
    series_id: str,
    session: SessionDep,
    history_days: Annotated[int, Query(ge=7, le=views.MAX_HISTORY_DAYS)] = 56,
) -> SeriesDetailOut:
    """One series: its stored lines with the full breakdown, the forecast and recent sales."""
    try:
        body = views.series_detail(session, run_id, series_id, history_days)
    except exports.ExportError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    return SeriesDetailOut.model_validate(body)
