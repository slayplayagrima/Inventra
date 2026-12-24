"""Uploads: sales history (with a preview), stock counts and calibration exports.

Sales and stock files may be CSV or .xlsx. The request body size is capped by the app while it
streams in (413 above the limit); row, panel and gap limits are checked by `inventra.ingest`.
"""

import json
from datetime import UTC, date, datetime
from typing import Annotated, Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from sqlalchemy import insert, select

from inventra.api.deps import FactoryDep, SettingsDep
from inventra.api.schemas import (
    CalibrationImportOut,
    SalesImportOut,
    SalesPreviewOut,
    StockImportOut,
)
from inventra.db.models import Dataset, InventorySnapshot, ModelRun, Series
from inventra.db.session import transaction
from inventra.ingest import (
    DateFormat,
    ImportLimits,
    ImportRejectedError,
    SalesFormat,
    import_sales,
    import_stock,
    preview_sales,
)
from inventra.services import batch, catalog

router = APIRouter(prefix="/api/v1/imports", tags=["imports"])
MAPPING_HELP = (
    'optional JSON object from canonical field to your column name, e.g. {"units": "qty"}; '
    "daily sales fields: date, store_id, item_id, units, sell_price, dept_id, cat_id, "
    "state_id, unit, returns_units; bill-line fields: date or timestamp, store_id, item_id, "
    "units, sell_price, dept_id, cat_id, state_id, unit, is_return, bill_id; "
    "stock fields: store_id, item_id, on_hand, on_order, as_of_day"
)
FormatForm = Annotated[
    SalesFormat,
    Form(description="daily: one row per store, item and date; lines: one row per bill line"),
]
SheetForm = Annotated[
    str | None,
    Form(max_length=100, description=".xlsx only: sheet name (default: the first sheet)"),
]
DateFormatForm = Annotated[
    DateFormat | None,
    Form(description="how dates are written; default YYYY-MM-DD (other formats are never guessed)"),
]
ClosedWeekdaysForm = Annotated[
    str | None,
    Form(
        max_length=100,
        description="weekdays the shop is always closed, such as SAT or SAT,SUN; store-wide days "
        "without sales on them are 'closed' and do not count as gaps (never guessed; the preview "
        "suggests them)",
    ),
]
ApplyAliasesForm = Annotated[
    bool,
    Form(
        description="rewrite old item codes to their catalog item using the stored SKU aliases "
        "before building daily totals (the aliases that matched join the dataset id)"
    ),
]
ReturnPrefixForm = Annotated[
    str | None,
    Form(
        max_length=20,
        description="lines only, needs bill_id: negative lines are returns only on bills starting "
        "with this prefix (such as C); other negative lines are stock adjustments",
    ),
]
TimezoneForm = Annotated[
    str | None,
    Form(
        max_length=64,
        description="store timezone, e.g. Asia/Kolkata; required for timestamps without a UTC "
        "offset",
    ),
]


def _mapping(raw: str | None) -> dict[str, str] | None:
    if raw is None or raw.strip() == "":
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ImportRejectedError("column_mapping must be a JSON object") from exc
    if not isinstance(value, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in value.items()
    ):
        raise ImportRejectedError("column_mapping must map field names to column names")
    return value


def _name(file: UploadFile) -> str:
    return (file.filename or "upload.csv")[:120]


@router.post("/sales", status_code=status.HTTP_201_CREATED)
def import_sales_csv(
    factory: FactoryDep,
    settings: SettingsDep,
    file: Annotated[UploadFile, File(description="CSV or .xlsx: daily rows or bill lines")],
    missing_day_policy: Annotated[
        Literal["zero", "missing"],
        Form(description="required: what an absent row inside an item's active range means"),
    ],
    column_mapping: Annotated[str | None, Form(description=MAPPING_HELP)] = None,
    format: FormatForm = "daily",
    sheet: SheetForm = None,
    date_format: DateFormatForm = None,
    timezone: TimezoneForm = None,
    closed_weekdays: ClosedWeekdaysForm = None,
    return_bill_prefix: ReturnPrefixForm = None,
    apply_item_aliases: ApplyAliasesForm = False,
) -> SalesImportOut:
    """Import sales as a new, content-addressed dataset (idempotent).

    Demand is gross units sold; returns are stored separately and never subtracted.
    """
    aliases = None
    if apply_item_aliases:
        with factory() as session:
            aliases = catalog.item_aliases(session)
    result = import_sales(
        file.file.read(),
        missing_day_policy=missing_day_policy,
        column_mapping=_mapping(column_mapping),
        limits=ImportLimits.from_settings(settings),
        format=format,
        sheet=sheet,
        date_format=date_format,
        timezone=timezone,
        closed_weekdays=closed_weekdays,
        return_bill_prefix=return_bill_prefix,
        item_aliases=aliases,
    )
    with factory() as session:
        created = session.get(Dataset, result.dataset_id) is None
    batch.load_dataset(
        factory,
        result.panel,
        result.dataset_id,
        f"client import {_name(file)}",
        origin="import",
        metadata=result.metadata,
    )
    return SalesImportOut(
        dataset_id=result.dataset_id,
        created=created,
        n_series=int(result.panel["id"].nunique()),
        gap_report=result.gap_report,
    )


@router.post("/sales/preview")
def preview_sales_file(
    file: Annotated[UploadFile, File(description="CSV or .xlsx: daily rows or bill lines")],
    column_mapping: Annotated[str | None, Form(description=MAPPING_HELP)] = None,
    format: FormatForm = "daily",
    sheet: SheetForm = None,
    date_format: DateFormatForm = None,
    timezone: TimezoneForm = None,
    return_bill_prefix: ReturnPrefixForm = None,
) -> SalesPreviewOut:
    """Show how the first rows would be read, with a suggested column mapping. Saves nothing."""
    return SalesPreviewOut(
        **preview_sales(
            file.file.read(),
            format=format,
            sheet=sheet,
            date_format=date_format,
            timezone=timezone,
            return_bill_prefix=return_bill_prefix,
            column_mapping=_mapping(column_mapping),
        )
    )


@router.post("/stock", status_code=status.HTTP_201_CREATED)
def import_stock_csv(
    factory: FactoryDep,
    settings: SettingsDep,
    file: Annotated[
        UploadFile, File(description="CSV or .xlsx: store_id, item_id, on_hand[, on_order]")
    ],
    dataset_id: Annotated[str, Form(max_length=64)],
    as_of_day: Annotated[
        date | None, Form(description="defaults to the dataset's last day")
    ] = None,
    column_mapping: Annotated[str | None, Form(description=MAPPING_HELP)] = None,
) -> StockImportOut:
    """Record stock counts (source "import"); a real count always beats demo stock."""
    with factory() as session:
        dataset = session.get(Dataset, dataset_id)
        if dataset is None or dataset.origin == "calibration-reference" or dataset.last_day is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no loaded dataset with that id")
        lookup = {
            (store, item): sid
            for sid, store, item in session.execute(
                select(Series.id, Series.store_id, Series.product_id).where(
                    Series.dataset_id == dataset_id
                )
            )
        }
        last_day = dataset.last_day
    stock = import_stock(
        file.file.read(),
        lookup,
        as_of_day or last_day,
        column_mapping=_mapping(column_mapping),
        max_rows=settings.max_import_rows,
    )
    now = datetime.now(UTC)
    note = f"imported stock count from {_name(file)}"
    with transaction(factory) as session:
        session.execute(
            insert(InventorySnapshot),
            [{**row, "source": "import", "note": note, "created_at": now} for row in stock.rows],
        )
    return StockImportOut(dataset_id=dataset_id, rows=len(stock.rows))


@router.post("/calibration", status_code=status.HTTP_201_CREATED)
def import_calibration_json(
    factory: FactoryDep,
    file: Annotated[UploadFile, File(description="calibration export JSON from the Step 6 study")],
) -> CalibrationImportOut:
    """Import lead-time calibration; used as "transferred" for datasets it was not measured on."""
    run_id = batch.import_calibration_bytes(factory, file.file.read(), _name(file))
    with factory() as session:
        run = session.get(ModelRun, run_id)
        assert run is not None
        return CalibrationImportOut(calibration_run_id=run_id, dataset_id=run.dataset_id)
