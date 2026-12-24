"""Catalog and supply files (items, SKU aliases, suppliers, supply terms, open orders, stock
counts) and read access to what is stored. The planner starts using these in a later step."""

from datetime import date
from typing import Annotated, Literal

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile, status

from inventra.api.deps import FactoryDep, SessionDep, SettingsDep
from inventra.api.routers.imports import MAPPING_HELP, DateFormatForm, SheetForm, _mapping, _name
from inventra.api.schemas import (
    CatalogImportOut,
    CatalogItemOut,
    CatalogPreviewOut,
    ItemDetailOut,
    SupplierOut,
)
from inventra.services import catalog

router = APIRouter(prefix="/api/v1/catalog", tags=["catalog"])
Kind = Literal[
    "items", "item-aliases", "suppliers", "supplier-items", "open-orders", "stock-counts"
]
KIND_HELP = (
    "items: item_id, name[, unit, dept_id, cat_id, status]; item-aliases: alias_code, item_id"
    "[, reason, note]; suppliers: supplier_id, name[, currency, min_order_value, "
    "default_lead_time_days, order_weekdays]; supplier-items: item_id, supplier_id[, "
    "supplier_sku, pack_size, moq, unit_cost, lead_time_days, preferred]; open-orders: "
    "order_ref, supplier_id, store_id, item_id, qty_ordered[, qty_received, order_day, "
    "expected_day]; stock-counts: store_id, item_id, on_hand[, counted_on, note]"
)
AsOfForm = Annotated[
    date | None,
    Form(
        description="open-orders: the day the snapshot was taken; stock-counts: the count day "
        "for rows without counted_on (both default to today, UTC)"
    ),
]


@router.post("/{kind}", status_code=status.HTTP_201_CREATED)
def import_catalog_file(
    kind: Kind,
    factory: FactoryDep,
    settings: SettingsDep,
    file: Annotated[UploadFile, File(description=f"CSV or .xlsx. {KIND_HELP}")],
    column_mapping: Annotated[str | None, Form(description=MAPPING_HELP)] = None,
    sheet: SheetForm = None,
    date_format: DateFormatForm = None,
    as_of_day: AsOfForm = None,
) -> CatalogImportOut:
    """Validate and store one file (all or nothing). Master data is upserted by key; open-order
    snapshots and stock counts are appended."""
    import_id, report = catalog.save(
        factory,
        kind,
        file.file.read(),
        _name(file),
        column_mapping=_mapping(column_mapping),
        sheet=sheet,
        as_of_day=as_of_day,
        date_format=date_format,
        max_rows=settings.max_import_rows,
    )
    return CatalogImportOut(import_id=import_id, kind=kind, report=report)


@router.post("/{kind}/preview")
def preview_catalog_file(
    kind: Kind,
    session: SessionDep,
    file: Annotated[UploadFile, File(description=f"CSV or .xlsx. {KIND_HELP}")],
    column_mapping: Annotated[str | None, Form(description=MAPPING_HELP)] = None,
    sheet: SheetForm = None,
    date_format: DateFormatForm = None,
    as_of_day: AsOfForm = None,
) -> CatalogPreviewOut:
    """Check the first rows against the stored catalog, with a suggested mapping. Saves nothing."""
    return CatalogPreviewOut(
        **catalog.preview(
            session,
            kind,
            file.file.read(),
            column_mapping=_mapping(column_mapping),
            sheet=sheet,
            as_of_day=as_of_day,
            date_format=date_format,
        )
    )


@router.get("/items")
def list_catalog_items(
    session: SessionDep,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[CatalogItemOut]:
    """Catalog items in id order."""
    items = catalog.list_items(session, limit=limit, offset=offset)
    return [CatalogItemOut.model_validate(i) for i in items]


@router.get("/items/{item_id}")
def get_catalog_item(item_id: str, session: SessionDep) -> ItemDetailOut:
    """An item with its aliases, supply terms, current open orders and latest count per store."""
    detail = catalog.item_detail(session, item_id)
    if detail is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no catalog item with that id")
    return ItemDetailOut(**detail)


@router.get("/suppliers")
def list_catalog_suppliers(session: SessionDep) -> list[SupplierOut]:
    """Every supplier in id order."""
    return [SupplierOut.model_validate(s) for s in catalog.list_suppliers(session)]


@router.get("/imports")
def list_catalog_imports(
    session: SessionDep, limit: Annotated[int, Query(ge=1, le=500)] = 50
) -> list[CatalogImportOut]:
    """The newest catalog and supply imports first, with their reports."""
    return [
        CatalogImportOut(
            import_id=i.id,
            kind=i.kind,
            report=i.report,
            file_name=i.file_name,
            content_sha256=i.content_sha256,
            created_at=i.created_at,
        )
        for i in catalog.list_imports(session, limit=limit)
    ]
