"""CSV exports anchored on one recommendation run and its parent runs.

Every export names a recommendation run; the forecast export uses that run's parent forecast
run, so the two files always describe the same model run. Supply-planner runs also have a
purchase-order export: one block per supplier and store, with the total against the supplier's
minimum order value. Supply lines carry their mode (M0 rule-based, M1 provisional, M2 validated
on this dataset) and stock check; a line whose count disagrees with the previous count minus
sales plus receipts has the status "count this item" and no quantity. Series without an order
quantity (insufficient observed history, no stock position, or a unit sold by weight or volume
that the uncertainty calibration does not cover) are included as rows with a reason instead of
being silently left out.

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
from inventra.db.models import (
    Forecast,
    InventorySnapshot,
    ModelRun,
    Recommendation,
    Series,
    Supplier,
)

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


SUPPLY_COLUMNS = (
    "supplier_id",
    "supplier_sku",
    "pack_size",
    "moq",
    "unit_cost",
    "currency",
    "order_value",
    "stock_counted_on",
    "on_hand_counted",
    "sold_since_count",
    "on_order_source",
    "quantity_steps",
    "uncertainty",
)
MODE_COLUMNS = ("mode", "stock_check")
ORDER_LIST_COLUMNS = (*ORDER_COLUMNS, *SUPPLY_COLUMNS, *MODE_COLUMNS)
COUNT_THIS_ITEM = "count this item"
REASONS = (
    ("insufficient_history", "insufficient observed history"),
    ("no_stock_position", "no stock position"),
    ("unit_not_calibrated", "unit not calibrated"),
    ("no_supplier_terms", "no supplier terms"),
    ("no_preferred_supplier", "choose a preferred supplier"),
    ("no_lead_time", "no lead time for the supplier"),
    ("lead_time_beyond_calibration", "lead time beyond calibration"),
)
PURCHASE_ORDER_COLUMNS = (
    "row_type",
    "supplier_id",
    "supplier_name",
    "store_id",
    "item_id",
    "supplier_sku",
    "order_quantity",
    "pack_size",
    "packs",
    "unit_cost",
    "currency",
    "order_value",
    "min_order_value",
    "shortfall",
    "note",
)


def is_supply_run(run: ModelRun) -> bool:
    """Whether a recommendation run came from the supply planner."""
    return run.config.get("planner") == "supply"


def _steps(breakdown: dict[str, Any]) -> str:
    steps = breakdown.get("quantity_steps")
    if not steps:
        return ""
    return (
        f"raw {steps['raw']:.4g} -> MOQ {steps['after_moq']:.4g} -> "
        f"{steps['packs']} packs = {steps['order_quantity']:g}"
    )


def order_list_csv(
    session: Session, run_id: str, lead_time_days: int | None, service_level_bp: int
) -> str:
    """Order list of a recommendation run, with a reason row for every series left out.

    Grid runs: one supported (lead time, service level). Supply runs: their one service level
    (each line has its own supplier lead time, so `lead_time_days` is not used).
    """
    records = order_list(session, run_id, lead_time_days, service_level_bp)
    return to_csv(
        ORDER_LIST_COLUMNS,
        (
            [" | ".join(r["warnings"]) if c == "warnings" else r[c] for c in ORDER_LIST_COLUMNS]
            for r in records
        ),
    )


def order_list(
    session: Session, run_id: str, lead_time_days: int | None, service_level_bp: int
) -> list[dict[str, Any]]:
    """The order list as records (the `ORDER_LIST_COLUMNS`, with `warnings` as a list); the CSV
    and the JSON view both come from it."""
    run = recommendation_run(session, run_id)
    supply = is_supply_run(run)
    every = repository.recommendations(session, run_id)
    lead = None if supply else (7 if lead_time_days is None else lead_time_days)
    settings = {(None if supply else r.lead_time_days, r.service_level_bp) for r in every}
    if settings and (lead, service_level_bp) not in settings:
        if supply:
            levels = sorted(f"{bp / 10_000:.2f}" for _, bp in settings)
            raise ExportError(f"unsupported service level; this run has {', '.join(levels)}")
        supported = sorted(f"L={lt}, service_level={bp / 10_000:.2f}" for lt, bp in settings)
        raise ExportError(f"unsupported setting; supported: {'; '.join(supported)}")
    recs = [
        r
        for r in every
        if (supply or r.lead_time_days == lead) and r.service_level_bp == service_level_bp
    ]
    keys = _series_keys(session, run.dataset_id)
    snapshot_ids = {r.inventory_snapshot_id for r in recs if r.inventory_snapshot_id is not None}
    snapshots = {
        s.id: s
        for s in session.scalars(
            select(InventorySnapshot).where(InventorySnapshot.id.in_(snapshot_ids))
        )
    }
    rows: list[list[Any]] = []
    for r in sorted(recs, key=lambda rec: keys.get(rec.series_id, ("", ""))):
        b = r.breakdown
        store, item = keys.get(r.series_id, ("", ""))
        if r.planner == "supply":
            on_hand, on_order, source = b["on_hand"], b["on_order"], b["stock_source"]
            extra: list[Any] = [
                r.supplier_id,
                b.get("supplier_sku"),
                b.get("pack_size"),
                r.moq,
                r.unit_cost,
                b.get("currency"),
                r.order_value,
                b.get("stock_counted_on"),
                b.get("on_hand_counted"),
                b.get("sold_since_count"),
                b.get("on_order_source"),
                _steps(b),
                b.get("uncertainty"),
                r.mode,
                r.stock_check,
            ]
        else:
            snap = snapshots[r.inventory_snapshot_id] if r.inventory_snapshot_id else None
            on_hand = None if snap is None else snap.on_hand
            on_order = None if snap is None else snap.on_order
            source = None if snap is None else snap.source
            extra = [None, None, r.case_pack] + [None] * (
                len(SUPPLY_COLUMNS) + len(MODE_COLUMNS) - 3
            )
        rows.append(
            [
                store,
                item,
                r.series_id,
                COUNT_THIS_ITEM if r.stock_check == "count_mismatch" else "ok",
                r.segment,
                r.lead_time_days,
                r.review_days,
                r.service_level_bp / 10_000,
                on_hand,
                on_order,
                source,
                round(r.expected_demand_protection_window, 4),
                round(r.safety_stock, 4),
                round(r.order_up_to_level, 4),
                r.inventory_position,
                r.order_quantity,
                None if r.days_of_cover is None else round(r.days_of_cover, 2),
                r.calibration_status,
                b.get("calibration_status_on_benchmark", r.calibration_status),
                list(b.get("warnings", [])),
                *extra,
            ]
        )
    for key, reason in REASONS:
        for series_id in run.metrics.get(key, {}).get("series", []):
            store, item = keys.get(series_id, ("", ""))
            row = [store, item, series_id, reason] + [None] * (len(ORDER_LIST_COLUMNS) - 4)
            row[ORDER_LIST_COLUMNS.index("warnings")] = []
            rows.append(row)
    return [dict(zip(ORDER_LIST_COLUMNS, row, strict=True)) for row in rows]


def purchase_orders_csv(session: Session, run_id: str) -> str:
    """One block per supplier and store: the lines to order, then the total against the
    supplier's minimum order value (quantities are never topped up)."""
    run = recommendation_run(session, run_id)
    if not is_supply_run(run):
        raise ExportError("purchase orders need a supply-planner run (planner='supply')")
    keys = _series_keys(session, run.dataset_id)
    names = {
        sid: name for sid, name in session.execute(select(Supplier.supplier_id, Supplier.name))
    }
    lines: dict[tuple[str, str], list[Recommendation]] = {}
    for r in repository.recommendations(session, run_id):
        if r.order_quantity > 0 and r.supplier_id is not None:
            store = keys.get(r.series_id, ("", ""))[0]
            lines.setdefault((r.supplier_id, store), []).append(r)
    totals = {(o["supplier_id"], o["store_id"]): o for o in run.metrics.get("supplier_orders", [])}
    rows: list[list[Any]] = []
    for (supplier_id, store), members in sorted(lines.items()):
        name = names.get(supplier_id)
        currency = members[0].breakdown.get("currency")
        for r in sorted(members, key=lambda rec: keys.get(rec.series_id, ("", ""))[1]):
            b = r.breakdown
            rows.append(
                [
                    "line",
                    supplier_id,
                    name,
                    store,
                    keys.get(r.series_id, ("", ""))[1],
                    b.get("supplier_sku"),
                    r.order_quantity,
                    b.get("pack_size"),
                    b.get("quantity_steps", {}).get("packs"),
                    r.unit_cost,
                    currency,
                    r.order_value,
                    None,
                    None,
                    " | ".join(w for w in b.get("warnings", []) if "borrowed" in w),
                ]
            )
        total = totals.get((supplier_id, store), {})
        notes = []
        if total.get("shortfall"):
            notes.append("below the minimum order value; quantities were not topped up")
        if total.get("lines_without_cost"):
            notes.append(f"{total['lines_without_cost']} lines without a unit cost")
        rows.append(
            [
                "total",
                supplier_id,
                name,
                store,
                None,
                None,
                None,
                None,
                None,
                None,
                currency,
                total.get("total_value"),
                total.get("min_order_value"),
                total.get("shortfall"),
                " | ".join(notes),
            ]
        )
    return to_csv(PURCHASE_ORDER_COLUMNS, rows)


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
