"""Catalog and supply data: validate a file against what is stored, then write it atomically.

Items, aliases, suppliers and supply terms are master data: a file upserts rows by key and
leaves rows it does not mention alone. Open-order snapshots and stock counts are appended and
never changed. Every accepted file is recorded in `catalog_imports` (kind, file name, SHA-256
and report), and every row it writes points at that record, so each value can be traced back
to the file it came from. A refused file writes nothing.
"""

import uuid
from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import func, insert, select, update
from sqlalchemy.orm import Session, sessionmaker

from inventra.db.models import (
    CatalogImport,
    CatalogItem,
    ItemAlias,
    ItemSupplier,
    OpenOrderLine,
    Series,
    StockCount,
    Store,
    Supplier,
)
from inventra.db.session import transaction
from inventra.ingest.catalog import (
    PREVIEW_ROWS,
    CatalogRows,
    parse_aliases,
    parse_items,
    suggest_mapping,
)
from inventra.ingest.common import ImportRejectedError
from inventra.ingest.supply import (
    parse_open_orders,
    parse_stock_counts,
    parse_supplier_items,
    parse_suppliers,
)

KINDS = ("items", "item-aliases", "suppliers", "supplier-items", "open-orders", "stock-counts")
MASTER: dict[str, tuple[Any, tuple[str, ...]]] = {
    "items": (CatalogItem, ("item_id",)),
    "item-aliases": (ItemAlias, ("alias_code",)),
    "suppliers": (Supplier, ("supplier_id",)),
    "supplier-items": (ItemSupplier, ("item_id", "supplier_id")),
}
APPENDED: dict[str, Any] = {"open-orders": OpenOrderLine, "stock-counts": StockCount}
CHUNK = 5_000


def item_aliases(session: Session) -> dict[str, str]:
    """Every stored alias: old code -> catalog item."""
    rows = session.execute(select(ItemAlias.alias_code, ItemAlias.item_id))
    return {alias: item for alias, item in rows}


def _item_units(session: Session) -> dict[str, str]:
    rows = session.execute(select(CatalogItem.item_id, CatalogItem.unit))
    return {item: unit for item, unit in rows}


def _series_units(session: Session) -> dict[str, set[str]]:
    units: dict[str, set[str]] = {}
    for item, unit in session.execute(select(Series.product_id, Series.unit).distinct()):
        units.setdefault(item, set()).add(unit)
    return units


def _ids(session: Session, column: Any) -> set[str]:
    return set(session.scalars(select(column)).all())


def parse(
    session: Session,
    kind: str,
    raw: bytes,
    *,
    column_mapping: dict[str, str] | None = None,
    sheet: str | None = None,
    as_of_day: date | None = None,
    date_format: str | None = None,
    max_rows: int = 1_000_000,
    nrows: int | None = None,
) -> CatalogRows:
    """Validate a file of `kind` against the stored catalog (nothing is written)."""
    common: dict[str, Any] = {
        "column_mapping": column_mapping,
        "sheet": sheet,
        "max_rows": max_rows,
        "nrows": nrows,
    }
    if kind == "items":
        return parse_items(
            raw,
            series_units=_series_units(session),
            alias_codes=_ids(session, ItemAlias.alias_code),
            **common,
        )
    if kind == "item-aliases":
        return parse_aliases(
            raw, items=_ids(session, CatalogItem.item_id), existing=item_aliases(session), **common
        )
    if kind == "suppliers":
        return parse_suppliers(raw, **common)
    if kind == "supplier-items":
        rows = session.execute(
            select(ItemSupplier.item_id, ItemSupplier.supplier_id).where(
                ItemSupplier.preferred.is_(True)
            )
        )
        preferred = {item: supplier for item, supplier in rows}
        return parse_supplier_items(
            raw,
            item_units=_item_units(session),
            suppliers=_ids(session, Supplier.supplier_id),
            preferred_now=preferred,
            **common,
        )
    day = as_of_day or datetime.now(UTC).date()
    if kind == "open-orders":
        return parse_open_orders(
            raw,
            as_of_day=day,
            item_units=_item_units(session),
            suppliers=_ids(session, Supplier.supplier_id),
            stores=_ids(session, Store.id),
            date_format=date_format,
            **common,
        )
    if kind == "stock-counts":
        return parse_stock_counts(
            raw,
            default_day=day,
            item_units=_item_units(session),
            stores=_ids(session, Store.id),
            date_format=date_format,
            **common,
        )
    raise ImportRejectedError(f"unknown catalog file kind {kind!r}", {"kinds": list(KINDS)})


def _plan_upsert(
    session: Session, model: Any, keys: tuple[str, ...], rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split rows into new keys and changed rows; identical stored rows are left out."""
    fields = [name for name in rows[0] if name not in keys]
    key_columns = [getattr(model, k) for k in keys]
    stored: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    wanted = {tuple(r[k] for k in keys) for r in rows}
    for record in session.execute(select(*key_columns, *(getattr(model, f) for f in fields))):
        key = tuple(record[: len(keys)])
        if key in wanted:
            stored[key] = tuple(record[len(keys) :])
    new, changed = [], []
    for row in rows:
        key = tuple(row[k] for k in keys)
        if key not in stored:
            new.append(row)
        elif stored[key] != tuple(row[f] for f in fields):
            changed.append(row)
    return new, changed


def save(
    factory: sessionmaker[Session],
    kind: str,
    raw: bytes,
    file_name: str,
    *,
    column_mapping: dict[str, str] | None = None,
    sheet: str | None = None,
    as_of_day: date | None = None,
    date_format: str | None = None,
    max_rows: int = 1_000_000,
) -> tuple[str, dict[str, Any]]:
    """Validate and store one file in a single transaction; returns (import id, report)."""
    with transaction(factory) as session:
        parsed = parse(
            session,
            kind,
            raw,
            column_mapping=column_mapping,
            sheet=sheet,
            as_of_day=as_of_day,
            date_format=date_format,
            max_rows=max_rows,
        )
        now = datetime.now(UTC)
        import_id = str(uuid.uuid4())
        new: list[dict[str, Any]] = []
        changed: list[dict[str, Any]] = []
        stamp: dict[str, Any] = {"import_id": import_id}
        if kind in MASTER:
            model, keys = MASTER[kind]
            new, changed = _plan_upsert(session, model, keys, parsed.rows)
            stamp["updated_at"] = now
        else:
            model = APPENDED[kind]
            new = parsed.rows
            if kind == "stock-counts":
                stamp["created_at"] = now
        report = {
            **parsed.report,
            "column_mapping": parsed.mapping,
            "n_inserted": len(new),
            "n_updated": len(changed),
            "n_unchanged": len(parsed.rows) - len(new) - len(changed),
        }
        session.execute(
            insert(CatalogImport),
            [
                {
                    "id": import_id,
                    "kind": kind,
                    "file_name": file_name[:120],
                    "content_sha256": parsed.content_sha256,
                    "n_rows": len(parsed.rows),
                    "report": report,
                    "created_at": now,
                }
            ],
        )
        for rows, statement in ((new, insert(model)), (changed, update(model))):
            for start in range(0, len(rows), CHUNK):
                session.execute(statement, [{**r, **stamp} for r in rows[start : start + CHUNK]])
    return import_id, report


def preview(
    session: Session,
    kind: str,
    raw: bytes,
    *,
    column_mapping: dict[str, str] | None = None,
    sheet: str | None = None,
    as_of_day: date | None = None,
    date_format: str | None = None,
) -> dict[str, Any]:
    """Check the first rows against the stored catalog; nothing is written, nothing is raised."""
    out: dict[str, Any] = {
        "saved": False,
        "kind": kind,
        "note": "preview of the first rows only; nothing was saved, and the whole file is "
        "validated on import",
        "suggested_mapping": {},
        "mapping_used": None,
        "sample": [],
        "report": None,
        "errors": [],
    }
    try:
        if kind not in KINDS:
            raise ImportRejectedError(f"unknown catalog file kind {kind!r}", {"kinds": list(KINDS)})
        out["suggested_mapping"] = suggest_mapping(raw, kind, sheet=sheet)
        parsed = parse(
            session,
            kind,
            raw,
            column_mapping=column_mapping,
            sheet=sheet,
            as_of_day=as_of_day,
            date_format=date_format,
            nrows=PREVIEW_ROWS,
        )
        out["mapping_used"] = parsed.mapping
        out["report"] = parsed.report
        out["sample"] = [
            {k: (str(v) if isinstance(v, date) else v) for k, v in row.items()}
            for row in parsed.rows
        ]
    except ImportRejectedError as exc:
        out["errors"].append({"message": str(exc), "details": exc.details})
    return out


def _latest_snapshot(session: Session) -> str | None:
    """The import id of the current open-orders snapshot (newest as_of_day, then newest file)."""
    row = session.execute(
        select(OpenOrderLine.import_id)
        .join(CatalogImport, CatalogImport.id == OpenOrderLine.import_id)
        .order_by(OpenOrderLine.as_of_day.desc(), CatalogImport.created_at.desc())
        .limit(1)
    ).first()
    return None if row is None else str(row[0])


def item_detail(session: Session, item_id: str) -> dict[str, Any] | None:
    """An item with its aliases, supply terms, current open orders and latest count per store."""
    item = session.get(CatalogItem, item_id)
    if item is None:
        return None
    aliases = session.scalars(
        select(ItemAlias).where(ItemAlias.item_id == item_id).order_by(ItemAlias.alias_code)
    ).all()
    terms = session.execute(
        select(ItemSupplier, Supplier)
        .join(Supplier, Supplier.supplier_id == ItemSupplier.supplier_id)
        .where(ItemSupplier.item_id == item_id)
        .order_by(ItemSupplier.preferred.desc(), ItemSupplier.supplier_id)
    ).all()
    snapshot = _latest_snapshot(session)
    orders = (
        session.scalars(
            select(OpenOrderLine)
            .where(OpenOrderLine.import_id == snapshot, OpenOrderLine.item_id == item_id)
            .order_by(OpenOrderLine.store_id, OpenOrderLine.order_ref)
        ).all()
        if snapshot is not None
        else []
    )
    newest = (
        select(StockCount.store_id, func.max(StockCount.counted_on).label("day"))
        .where(StockCount.item_id == item_id)
        .group_by(StockCount.store_id)
        .subquery()
    )
    candidates = session.scalars(
        select(StockCount)
        .join(
            newest,
            (newest.c.store_id == StockCount.store_id) & (newest.c.day == StockCount.counted_on),
        )
        .where(StockCount.item_id == item_id)
        .order_by(StockCount.store_id, StockCount.id.desc())
    ).all()
    counts: dict[str, StockCount] = {}
    for count in candidates:
        counts.setdefault(count.store_id, count)  # same day twice: the later upload wins
    return {
        "item_id": item.item_id,
        "name": item.name,
        "unit": item.unit,
        "dept_id": item.dept_id,
        "cat_id": item.cat_id,
        "status": item.status,
        "aliases": [
            {"alias_code": a.alias_code, "reason": a.reason, "note": a.note} for a in aliases
        ],
        "suppliers": [
            {
                "supplier_id": s.supplier_id,
                "name": s.name,
                "supplier_sku": t.supplier_sku,
                "pack_size": t.pack_size,
                "moq": t.moq,
                "unit_cost": t.unit_cost,
                "currency": s.currency,
                "lead_time_days": t.lead_time_days,
                "effective_lead_time_days": (
                    t.lead_time_days if t.lead_time_days is not None else s.default_lead_time_days
                ),
                "preferred": t.preferred,
            }
            for t, s in terms
        ],
        "open_orders": {
            "snapshot_import_id": snapshot,
            "as_of_day": str(orders[0].as_of_day) if orders else None,
            "lines": [
                {
                    "order_ref": o.order_ref,
                    "supplier_id": o.supplier_id,
                    "store_id": o.store_id,
                    "qty_ordered": o.qty_ordered,
                    "qty_received": o.qty_received,
                    "qty_outstanding": o.qty_ordered - o.qty_received,
                    "order_day": None if o.order_day is None else str(o.order_day),
                    "expected_day": None if o.expected_day is None else str(o.expected_day),
                }
                for o in orders
            ],
        },
        "stock_counts": [
            {
                "store_id": c.store_id,
                "counted_on": str(c.counted_on),
                "on_hand": c.on_hand,
                "note": c.note,
            }
            for c in counts.values()
        ],
    }


def list_items(session: Session, *, limit: int, offset: int) -> list[CatalogItem]:
    """Catalog items in id order."""
    return list(
        session.scalars(
            select(CatalogItem).order_by(CatalogItem.item_id).limit(limit).offset(offset)
        ).all()
    )


def list_suppliers(session: Session) -> list[Supplier]:
    """Every supplier in id order."""
    return list(session.scalars(select(Supplier).order_by(Supplier.supplier_id)).all())


def list_imports(session: Session, *, limit: int) -> list[CatalogImport]:
    """The newest catalog imports first."""
    return list(
        session.scalars(
            select(CatalogImport).order_by(CatalogImport.created_at.desc()).limit(limit)
        ).all()
    )


# --- planning inputs (read by the supply planner) ------------------------------------------


def supply_terms(session: Session) -> dict[str, list[dict[str, Any]]]:
    """Every item's supply terms joined with its supplier's defaults, preferred first."""
    out: dict[str, list[dict[str, Any]]] = {}
    rows = session.execute(
        select(ItemSupplier, Supplier)
        .join(Supplier, Supplier.supplier_id == ItemSupplier.supplier_id)
        .order_by(ItemSupplier.item_id, ItemSupplier.preferred.desc(), ItemSupplier.supplier_id)
    )
    for term, supplier in rows:
        out.setdefault(term.item_id, []).append(
            {
                "supplier_id": supplier.supplier_id,
                "supplier_sku": term.supplier_sku,
                "pack_size": term.pack_size,
                "moq": term.moq,
                "unit_cost": term.unit_cost,
                "lead_time_days": (
                    term.lead_time_days
                    if term.lead_time_days is not None
                    else supplier.default_lead_time_days
                ),
                "lead_time_source": "item" if term.lead_time_days is not None else "supplier",
                "order_weekdays": supplier.order_weekdays,
                "preferred": term.preferred,
                "currency": supplier.currency,
                "min_order_value": supplier.min_order_value,
            }
        )
    return out


def suppliers_by_id(session: Session) -> dict[str, dict[str, Any]]:
    """Each supplier's name, currency and minimum order value."""
    return {
        s.supplier_id: {
            "name": s.name,
            "currency": s.currency,
            "min_order_value": s.min_order_value,
        }
        for s in session.scalars(select(Supplier))
    }


def latest_counts(session: Session) -> dict[tuple[str, str], StockCount]:
    """The current count per (store, item): the latest `counted_on`, then the later upload."""
    best: dict[tuple[str, str], StockCount] = {}
    for count in session.scalars(select(StockCount).order_by(StockCount.id)):
        key = (count.store_id, count.item_id)
        current = best.get(key)
        if current is None or count.counted_on >= current.counted_on:
            best[key] = count
    return best


def previous_counts(session: Session) -> dict[tuple[str, str], StockCount]:
    """The count before the current one per (store, item), on an earlier day."""
    by_key: dict[tuple[str, str], list[StockCount]] = {}
    for count in session.scalars(select(StockCount).order_by(StockCount.id)):
        by_key.setdefault((count.store_id, count.item_id), []).append(count)
    out: dict[tuple[str, str], StockCount] = {}
    for key, counts in by_key.items():
        latest = max(c.counted_on for c in counts)
        earlier = [c for c in counts if c.counted_on < latest]
        if earlier:
            out[key] = max(earlier, key=lambda c: (c.counted_on, c.id))
    return out


def received_lines(session: Session) -> dict[tuple[str, str], list[tuple[date, float]]]:
    """Received quantities on the current open-orders snapshot per (store, item), each dated by
    its expected day, else its order day (lines with neither are left out). The snapshot does
    not say when goods arrived, so this date is an approximation."""
    snapshot = _latest_snapshot(session)
    out: dict[tuple[str, str], list[tuple[date, float]]] = {}
    if snapshot is None:
        return out
    for line in session.scalars(select(OpenOrderLine).where(OpenOrderLine.import_id == snapshot)):
        day = line.expected_day or line.order_day
        if line.qty_received > 0 and day is not None:
            out.setdefault((line.store_id, line.item_id), []).append((day, line.qty_received))
    return out


def min_max_rules(session: Session) -> dict[str, tuple[float, float]]:
    """Items with the shop's own (min_stock, max_stock) rule."""
    rows = session.execute(
        select(CatalogItem.item_id, CatalogItem.min_stock, CatalogItem.max_stock).where(
            CatalogItem.max_stock.is_not(None)
        )
    )
    return {item: (float(low or 0.0), float(high or 0.0)) for item, low, high in rows}


def outstanding_orders(
    session: Session,
) -> tuple[str | None, date | None, dict[tuple[str, str], float]]:
    """The current open-orders snapshot: (import id, as-of day, outstanding per store x item)."""
    snapshot = _latest_snapshot(session)
    if snapshot is None:
        return None, None, {}
    outstanding: dict[tuple[str, str], float] = {}
    as_of: date | None = None
    for line in session.scalars(select(OpenOrderLine).where(OpenOrderLine.import_id == snapshot)):
        key = (line.store_id, line.item_id)
        outstanding[key] = outstanding.get(key, 0.0) + line.qty_ordered - line.qty_received
        as_of = line.as_of_day
    return snapshot, as_of, outstanding
