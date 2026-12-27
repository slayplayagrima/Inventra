"""Read-only views for the web app: a run's order list as records, and one series in detail.

Nothing here computes a new number. The order list is the same as `orders.csv`
(`exports.order_list`); the series view returns the stored lines with their breakdown, the
parent forecast run's path and the recorded sales of the last weeks, decoded from compact
storage (a day without a stored row is a zero from the series' first day on).
"""

from datetime import date, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from inventra.db import repository
from inventra.db.models import CatalogItem, DailySales, Dataset, Recommendation, Series
from inventra.ingest.sales import WEEKDAYS
from inventra.services import exports
from inventra.services.batch import closed_weekdays_of, to_bp

MAX_HISTORY_DAYS = 365
LINE_FIELDS = (
    "lead_time_days",
    "review_days",
    "service_level_bp",
    "case_pack",
    "segment",
    "calibration_status",
    "expected_demand_lead_time",
    "expected_demand_protection_window",
    "safety_stock",
    "order_up_to_level",
    "inventory_position",
    "order_quantity_raw",
    "order_quantity",
    "days_of_cover",
    "planner",
    "supplier_id",
    "moq",
    "unit_cost",
    "order_value",
    "mode",
    "stock_check",
    "breakdown",
)


def settings_of(session: Session, run_id: str) -> list[tuple[int | None, int]]:
    """Every (lead time, service level in bp) a run stores; the lead time is None for supply
    runs, whose lines each have their supplier's lead time."""
    run = exports.recommendation_run(session, run_id)
    supply = exports.is_supply_run(run)
    query = (
        select(Recommendation.lead_time_days, Recommendation.service_level_bp)
        .where(Recommendation.model_run_id == run_id)
        .distinct()
    )
    found = {(None if supply else lead, bp) for lead, bp in session.execute(query)}
    if not found and supply:
        found = {(None, to_bp(float(run.config.get("service_level", 0.95))))}
    return sorted(found, key=lambda s: (s[0] or 0, s[1]))


def default_setting(settings: list[tuple[int | None, int]]) -> tuple[int | None, int]:
    """L=7 at 0.95 when stored, else the first stored setting."""
    for preferred in ((None, 9500), (7, 9500)):
        if preferred in settings:
            return preferred
    if not settings:
        raise exports.ExportError("the run has no stored lines")
    return settings[0]


def plan_lines(
    session: Session, run_id: str, lead_time_days: int | None, service_level_bp: int | None
) -> dict[str, Any]:
    """The order list of one setting as records, with the settings the run offers."""
    run = exports.recommendation_run(session, run_id)
    settings = settings_of(session, run_id)
    lead, bp = default_setting(settings)
    if service_level_bp is not None:
        bp = service_level_bp
    if lead_time_days is not None and not exports.is_supply_run(run):
        lead = lead_time_days
    records = exports.order_list(session, run_id, lead, bp)
    return {
        "run_id": run_id,
        "planner": "supply" if exports.is_supply_run(run) else "grid",
        "dataset_id": run.dataset_id,
        "service_level": bp / 10_000,
        "lead_time_days": lead,
        "settings": [{"lead_time_days": lt, "service_level": b / 10_000} for lt, b in settings],
        "lines": records,
    }


def _history(session: Session, series: Series, last_day: date, days: int) -> list[dict[str, Any]]:
    first = last_day - timedelta(days=days - 1)
    stored = {
        row.day: row
        for row in session.scalars(
            select(DailySales).where(
                DailySales.series_id == series.id,
                DailySales.day >= first,
                DailySales.day <= last_day,
            )
        )
    }
    out: list[dict[str, Any]] = []
    for offset in range(days):
        day = first + timedelta(days=offset)
        row = stored.get(day)
        if row is not None:
            out.append({"day": day, "units": row.units, "day_status": row.day_status})
        elif series.first_day is not None and day < series.first_day:
            out.append({"day": day, "units": None, "day_status": "prelaunch"})
        else:
            out.append({"day": day, "units": 0.0, "day_status": "observed"})
    return out


def series_detail(
    session: Session, run_id: str, series_id: str, history_days: int = 56
) -> dict[str, Any]:
    """One series of a recommendation run, for the "why this quantity" page."""
    run = exports.recommendation_run(session, run_id)
    series = session.get(Series, series_id)
    if series is None or series.dataset_id != run.dataset_id:
        raise exports.ExportError("no series with that id in this run's dataset")
    dataset = session.get(Dataset, run.dataset_id)
    lines = [
        {field: getattr(r, field) for field in LINE_FIELDS}
        for r in sorted(
            repository.recommendations(session, run_id, series_id),
            key=lambda r: (r.lead_time_days, r.service_level_bp),
        )
    ]
    skipped = None
    for key, reason in exports.REASONS:
        if series_id in run.metrics.get(key, {}).get("series", []):
            skipped = reason
    forecast = (
        []
        if run.parent_forecast_run_id is None
        else [
            {"day": f.day, "forecast_mean": f.mean}
            for f in repository.forecasts(session, run.parent_forecast_run_id, series_id)
        ]
    )
    history = (
        []
        if dataset is None or dataset.last_day is None
        else _history(
            session, series, dataset.last_day, max(1, min(history_days, MAX_HISTORY_DAYS))
        )
    )
    item = session.get(CatalogItem, series.product_id)
    return {
        "run_id": run_id,
        "series_id": series_id,
        "store_id": series.store_id,
        "item_id": series.product_id,
        "unit": series.unit,
        "item_name": None if item is None else item.name,
        "lines": lines,
        "skipped_reason": skipped,
        "forecast": forecast,
        "history": history,
        "closed_weekdays": [WEEKDAYS[d] for d in closed_weekdays_of(session, run.dataset_id)],
    }
