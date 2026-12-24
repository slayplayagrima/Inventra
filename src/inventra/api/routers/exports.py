"""CSV downloads anchored on a recommendation run (and its parent forecast run)."""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Response, status

from inventra.api.deps import SessionDep
from inventra.services import exports
from inventra.services.batch import to_bp

router = APIRouter(prefix="/api/v1/exports", tags=["exports"])


def _csv(body: str, filename: str, headers: dict[str, str]) -> Response:
    return Response(
        content=body,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"', **headers},
    )


@router.get("/{run_id}/orders.csv")
def orders_csv(
    run_id: str,
    session: SessionDep,
    lead_time_days: Annotated[
        int | None,
        Query(
            ge=0,
            le=365,
            description="grid runs only (default 7); supply runs use each "
            "item's supplier lead time",
        ),
    ] = None,
    service_level: Annotated[float, Query(gt=0.0, lt=1.0)] = 0.95,
) -> Response:
    """Order list for one supported setting, with reasons for skipped series."""
    try:
        body = exports.order_list_csv(session, run_id, lead_time_days, to_bp(service_level))
        headers = exports.provenance_headers(session, run_id)
    except exports.ExportError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    lead = "supply" if lead_time_days is None else f"L{lead_time_days}"
    name = f"orders_{run_id[:8]}_{lead}_sl{to_bp(service_level)}.csv"
    return _csv(body, name, headers)


@router.get("/{run_id}/forecasts.csv")
def forecasts_csv(run_id: str, session: SessionDep) -> Response:
    """28-day point forecasts from the recommendation run's parent forecast run."""
    try:
        body = exports.forecast_csv(session, run_id)
        headers = exports.provenance_headers(session, run_id)
    except exports.ExportError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    return _csv(body, f"forecasts_{run_id[:8]}.csv", headers)


@router.get("/{run_id}/purchase-orders.csv")
def purchase_orders_csv(run_id: str, session: SessionDep) -> Response:
    """Supply-planner runs: lines to order per supplier and store, with each block's total
    against the supplier's minimum order value."""
    try:
        body = exports.purchase_orders_csv(session, run_id)
        headers = exports.provenance_headers(session, run_id)
    except exports.ExportError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    return _csv(body, f"purchase_orders_{run_id[:8]}.csv", headers)
