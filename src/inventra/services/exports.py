"""CSV exports anchored on one recommendation run and its parent runs.

Every export names a recommendation run; the forecast export uses that run's parent forecast
run, so the two files always describe the same model run. Series without an order quantity
(insufficient observed history, no stock position, or a unit sold by weight or volume that
the uncertainty calibration does not cover) are included as rows with a reason
instead of being silently left out.

Cells that a spreadsheet could interpret as a formula (text starting with =, +, -, @, tab or
carriage return) are prefixed with a single quote (CSV injection defence). Numeric values are
written as numbers and are not affected.
"""

import csv
import io
from collections.abc import Iterable, Sequence
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from inventra.db import repository
from inventra.db.models import Forecast, InventorySnapshot, ModelRun, Series

FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
ORDER_COLUMNS = (
    "store_id",
    "item_id",
    "series_id",
    "status",
    "segment",
    "lead_time_days",
    "review_days",
    "service_level",
    "on_hand",
    "on_order",
    "stock_source",
    "expected_demand_protection_window",
    "safety_stock",
    "order_up_to_level",
    "inventory_position",
    "order_quantity",
    "days_of_cover",
    "calibration_status",
    "calibration_status_on_benchmark",
    "warnings",
)
FORECAST_COLUMNS = ("store_id", "item_id", "series_id", "h", "day", "forecast_mean")


class ExportError(LookupError):
    """The requested run or setting does not exist."""


def safe_cell(value: Any) -> Any:
    """Neutralise text that a spreadsheet would execute as a formula."""
    if isinstance(value, str) and value.startswith(FORMULA_PREFIXES):
        return "'" + value
    return value


def to_csv(columns: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """Write rows as CSV with every text cell made formula-safe."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow([safe_cell(c) for c in columns])
    for row in rows:
        writer.writerow(["" if v is None else safe_cell(v) for v in row])
    return buffer.getvalue()


def recommendation_run(session: Session, run_id: str) -> ModelRun:
    """A succeeded recommendation run, or `ExportError`."""
    run = session.get(ModelRun, run_id)
    if run is None or run.kind != "recommendation" or run.status != "succeeded":
        raise ExportError("no succeeded recommendation run with that id")
    return run


def _series_keys(session: Session, dataset_id: str) -> dict[str, tuple[str, str]]:
    query = select(Series.id, Series.store_id, Series.product_id).where(
        Series.dataset_id == dataset_id
    )
    return {sid: (store, item) for sid, store, item in session.execute(query)}


def order_list_csv(
    session: Session, run_id: str, lead_time_days: int, service_level_bp: int
) -> str:
    """Order list for one supported (lead time, service level) of a recommendation run."""
    run = recommendation_run(session, run_id)
    every = repository.recommendations(session, run_id)
    settings = {(r.lead_time_days, r.service_level_bp) for r in every}
    if settings and (lead_time_days, service_level_bp) not in settings:
        supported = sorted(f"L={lt}, service_level={bp / 10_000:.2f}" for lt, bp in settings)
        raise ExportError(f"unsupported setting; supported: {'; '.join(supported)}")
    recs = [
        r
        for r in every
        if r.lead_time_days == lead_time_days and r.service_level_bp == service_level_bp
    ]
    keys = _series_keys(session, run.dataset_id)
    snapshots = {
        s.id: s
        for s in session.scalars(
            select(InventorySnapshot).where(
                InventorySnapshot.id.in_({r.inventory_snapshot_id for r in recs})
            )
        )
    }
    rows: list[list[Any]] = []
    for r in sorted(recs, key=lambda rec: keys.get(rec.series_id, ("", ""))):
        snap = snapshots[r.inventory_snapshot_id]
        store, item = keys.get(r.series_id, ("", ""))
        rows.append(
            [
                store,
                item,
                r.series_id,
                "ok",
                r.segment,
                r.lead_time_days,
                r.review_days,
                r.service_level_bp / 10_000,
                snap.on_hand,
                snap.on_order,
                snap.source,
                round(r.expected_demand_protection_window, 4),
                round(r.safety_stock, 4),
                round(r.order_up_to_level, 4),
                r.inventory_position,
                r.order_quantity,
                None if r.days_of_cover is None else round(r.days_of_cover, 2),
                r.calibration_status,
                r.breakdown.get("calibration_status_on_benchmark", r.calibration_status),
                " | ".join(r.breakdown.get("warnings", [])),
            ]
        )
    reasons = (
        ("insufficient_history", "insufficient observed history"),
        ("no_stock_position", "no stock position"),
        ("unit_not_calibrated", "unit not calibrated"),
    )
    for key, reason in reasons:
        for series_id in run.metrics.get(key, {}).get("series", []):
            store, item = keys.get(series_id, ("", ""))
            rows.append([store, item, series_id, reason] + [None] * (len(ORDER_COLUMNS) - 4))
    return to_csv(ORDER_COLUMNS, rows)


def forecast_csv(session: Session, run_id: str) -> str:
    """The 28-day point forecasts of the recommendation run's parent forecast run."""
    run = recommendation_run(session, run_id)
    if run.parent_forecast_run_id is None:
        raise ExportError("recommendation run has no parent forecast run")
    keys = _series_keys(session, run.dataset_id)
    query = (
        select(Forecast.series_id, Forecast.h, Forecast.day, Forecast.mean)
        .where(Forecast.model_run_id == run.parent_forecast_run_id)
        .order_by(Forecast.series_id, Forecast.h)
    )
    rows = (
        [*keys.get(sid, ("", "")), sid, h, day.isoformat(), round(mean, 4)]
        for sid, h, day, mean in session.execute(query)
    )
    return to_csv(FORECAST_COLUMNS, rows)


def provenance_headers(session: Session, run_id: str) -> dict[str, str]:
    """Response headers that tie an export to its runs, dataset and code version."""
    run = recommendation_run(session, run_id)
    return {
        "X-Inventra-Recommendation-Run": run.id,
        "X-Inventra-Forecast-Run": run.parent_forecast_run_id or "",
        "X-Inventra-Calibration-Run": run.parent_calibration_run_id or "",
        "X-Inventra-Dataset": run.dataset_id,
        "X-Inventra-Code-Version": run.code_version,
    }
