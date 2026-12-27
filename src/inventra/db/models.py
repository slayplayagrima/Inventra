"""Database schema (SQLAlchemy 2.0, portable across SQLite and PostgreSQL).

Service levels are stored as integer basis points (`service_level_bp`, e.g. 9500 = 0.95) so
that keys and API lookups never depend on floating-point equality. Daily sales may be missing:
`units` is NULL exactly when `day_status` is one of the missing classes (pre-launch, store-wide
gap, item gap, trailing gap, or a declared weekly closing day), and such days are masked in
fitting, never treated as zero.
Immutability is enforced in the application (ORM events), not by the database itself.

Three groups of tables:

- **Reference data:** `datasets`, `stores`, `products`, `series`, `daily_sales`,
  `series_prices`, `calendar_days`. Loaded from a validated panel and keyed by its dataset hash.
  Daily sales are stored compactly: rows that storage can imply (pre-launch days, and zeros with
  the dataset's implied zero status) are left out, prices are stored as change points and SNAP
  and events per store and day. `inventra.db.sparse` encodes and decodes them; read sales
  through `services.batch.panel_from_db`, never from `daily_sales` alone.
- **Model runs:** `model_runs` plus the rows each run produces, which reference it:
  `series_fits`, `forecasts`, `calibration_entries` and `recommendations`. A run and all its
  rows are written in one transaction, with the run's status already final. So readers never
  see a partial run, and a run is never modified afterwards (see `IMMUTABLE`).
- **Stock positions:** `inventory_snapshots`, append-only. The newest snapshot per series is
  the current position, and every snapshot records its source (for example "demo-simulated" or
  "manual").
- **Catalog and supply:** `catalog_items`, `item_aliases`, `suppliers` and `item_suppliers`
  (master data, upserted by key), and `open_order_lines` and `stock_counts` (append-only). They
  are not tied to a sales dataset, so they survive a re-import of sales. Every file that changes
  them is recorded in `catalog_imports`, and every row points at the import that last wrote it.

**Calibration support versus validation.** A (model, segment, lead time, service level)
combination is *supported* only if a calibration entry exists for it; anything else is
unsupported. A supported entry carries its own `status`: "validated", "not_validated" or
"not_checked". Validation is never inferred from the fact that a setting was evaluated.
"""

from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    event,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Mapper, mapped_column

RUN_KINDS = ("forecast", "calibration", "recommendation", "validation", "monitoring")
DAY_STATUSES = (
    "observed",
    "zero_filled",
    "prelaunch",
    "store_gap",
    "item_gap",
    "trailing_gap",
    "closed",
)
MISSING_DAY_STATUSES = ("prelaunch", "store_gap", "item_gap", "trailing_gap", "closed")
STOCK_SOURCES = ("demo-simulated", "manual", "import", "vision-confirmed", "invoice-confirmed")
DATASET_ORIGINS = ("benchmark", "import", "calibration-reference")
RUN_STATUSES = ("succeeded", "failed")
CALIBRATION_STATUSES = ("validated", "not_validated", "not_checked")
CALIBRATION_KINDS = ("anchor", "interpolated")
MODES = ("M0", "M1", "M2")
STOCK_CHECKS = ("ok", "no_real_count", "stale_count", "count_mismatch")


class Base(DeclarativeBase):
    """Declarative base for every table."""


class Dataset(Base):
    """A loaded, validated panel (one per dataset hash)."""

    __tablename__ = "datasets"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source: Mapped[str] = mapped_column(String(200))
    n_series: Mapped[int] = mapped_column(Integer)
    first_day: Mapped[date | None] = mapped_column(Date, nullable=True)
    last_day: Mapped[date | None] = mapped_column(Date, nullable=True)
    scope_note: Mapped[str] = mapped_column(Text)
    loaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    origin: Mapped[str] = mapped_column(String(30), server_default="benchmark")
    missing_day_policy: Mapped[str | None] = mapped_column(String(20), nullable=True)
    closure_day_allowance: Mapped[int | None] = mapped_column(Integer, nullable=True)
    max_missing_share: Mapped[float | None] = mapped_column(Float, nullable=True)
    column_mapping: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    gap_report: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    content_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    import_format: Mapped[str | None] = mapped_column(String(20), nullable=True)
    import_options: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    implicit_zero_status: Mapped[str | None] = mapped_column(String(20), nullable=True)
    first_d_num: Mapped[int | None] = mapped_column(Integer, nullable=True)


class Store(Base):
    """A store and its state."""

    __tablename__ = "stores"

    id: Mapped[str] = mapped_column(String(20), primary_key=True)
    state: Mapped[str] = mapped_column(String(10))


class Product(Base):
    """An item with its department and category."""

    __tablename__ = "products"

    id: Mapped[str] = mapped_column(String(60), primary_key=True)
    dept_id: Mapped[str] = mapped_column(String(40))
    cat_id: Mapped[str] = mapped_column(String(40))


class Series(Base):
    """A product sold in a store (one demand time series)."""

    __tablename__ = "series"

    id: Mapped[str] = mapped_column(String(100), primary_key=True)
    product_id: Mapped[str] = mapped_column(ForeignKey("products.id"))
    store_id: Mapped[str] = mapped_column(ForeignKey("stores.id"))
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id"))
    unit: Mapped[str] = mapped_column(String(10), server_default="piece")
    first_day: Mapped[date | None] = mapped_column(Date, nullable=True)


class DailySales(Base):
    """Stored daily sales rows (gross units sold, in the series' unit) and returns.

    Only rows that storage cannot imply are present; see `inventra.db.sparse`.
    """

    __tablename__ = "daily_sales"

    series_id: Mapped[str] = mapped_column(ForeignKey("series.id"), primary_key=True)
    day: Mapped[date] = mapped_column(Date, primary_key=True)
    d_num: Mapped[int] = mapped_column(Integer)
    units: Mapped[float | None] = mapped_column(Float, nullable=True)
    returns_units: Mapped[float | None] = mapped_column(Float, nullable=True)
    day_status: Mapped[str] = mapped_column(String(20), server_default="observed")


class SeriesPrice(Base):
    """A price run: the series' price from `from_day` until its next run (NULL = unknown)."""

    __tablename__ = "series_prices"

    series_id: Mapped[str] = mapped_column(ForeignKey("series.id"), primary_key=True)
    from_day: Mapped[date] = mapped_column(Date, primary_key=True)
    price: Mapped[float | None] = mapped_column(Float, nullable=True)


class CalendarDay(Base):
    """SNAP flag and event name of one store on one day of a dataset."""

    __tablename__ = "calendar_days"

    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id"), primary_key=True)
    store_id: Mapped[str] = mapped_column(ForeignKey("stores.id"), primary_key=True)
    day: Mapped[date] = mapped_column(Date, primary_key=True)
    snap: Mapped[int] = mapped_column(Integer)
    event_name: Mapped[str | None] = mapped_column(String(60), nullable=True)


class ModelRun(Base):
    """One immutable batch run with full provenance."""

    __tablename__ = "model_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    kind: Mapped[str] = mapped_column(String(20), index=True)
    status: Mapped[str] = mapped_column(String(20))
    model: Mapped[str] = mapped_column(String(60))
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id"))
    cutoff_day: Mapped[date | None] = mapped_column(Date, nullable=True)
    horizon_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    parent_forecast_run_id: Mapped[str | None] = mapped_column(
        ForeignKey("model_runs.id"), nullable=True
    )
    parent_calibration_run_id: Mapped[str | None] = mapped_column(
        ForeignKey("model_runs.id"), nullable=True
    )
    code_version: Mapped[str] = mapped_column(String(80))
    config: Mapped[dict[str, Any]] = mapped_column(JSON)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class SeriesFit(Base):
    """Per-series state of a forecast run: segment at the cutoff and fitted parameters."""

    __tablename__ = "series_fits"

    model_run_id: Mapped[str] = mapped_column(ForeignKey("model_runs.id"), primary_key=True)
    series_id: Mapped[str] = mapped_column(ForeignKey("series.id"), primary_key=True)
    segment: Mapped[str] = mapped_column(String(20))
    adi: Mapped[float | None] = mapped_column(Float, nullable=True)
    cv2: Mapped[float | None] = mapped_column(Float, nullable=True)
    params: Mapped[dict[str, Any]] = mapped_column(JSON)


class Forecast(Base):
    """A daily point forecast from a forecast run (h = 1 is the day after the cutoff)."""

    __tablename__ = "forecasts"

    model_run_id: Mapped[str] = mapped_column(ForeignKey("model_runs.id"), primary_key=True)
    series_id: Mapped[str] = mapped_column(ForeignKey("series.id"), primary_key=True)
    h: Mapped[int] = mapped_column(Integer, primary_key=True)
    day: Mapped[date] = mapped_column(Date)
    mean: Mapped[float] = mapped_column(Float)


class CalibrationEntry(Base):
    """A supported (model, segment, lead time, service level) with its validation status."""

    __tablename__ = "calibration_entries"
    __table_args__ = (
        UniqueConstraint(
            "model_run_id",
            "model",
            "segment",
            "lead_time_days",
            "service_level_bp",
            name="uq_calibration_entry",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_run_id: Mapped[str] = mapped_column(ForeignKey("model_runs.id"))
    model: Mapped[str] = mapped_column(String(60))
    segment: Mapped[str] = mapped_column(String(20))
    lead_time_days: Mapped[int] = mapped_column(Integer)
    review_days: Mapped[int] = mapped_column(Integer)
    service_level_bp: Mapped[int] = mapped_column(Integer)
    error_quantile: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(20))
    overall_coverage: Mapped[float | None] = mapped_column(Float, nullable=True)
    segment_coverage: Mapped[float | None] = mapped_column(Float, nullable=True)
    n_calibration_windows: Mapped[int] = mapped_column(Integer)
    # W = L + R; "anchor" entries were calibrated, "interpolated" ones are linear in W between
    # two anchors (see inventory.windows)
    window_days: Mapped[int] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(String(20), server_default="anchor")
    n_origins: Mapped[int | None] = mapped_column(Integer, nullable=True)


class InventorySnapshot(Base):
    """An append-only stock position; the newest per series is current."""

    __tablename__ = "inventory_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    series_id: Mapped[str] = mapped_column(ForeignKey("series.id"), index=True)
    on_hand: Mapped[float] = mapped_column(Float)
    on_order: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(40))
    as_of_day: Mapped[date] = mapped_column(Date)
    note: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class Recommendation(Base):
    """A batch-computed order recommendation with its full breakdown.

    The grid planner stores one line per supported (lead time, service level) and the stock
    snapshot it used. The supply planner stores one line per series at the job's service level,
    with the supplier's lead time and terms, and the stock count or snapshot and the open-orders
    snapshot it used (one of `inventory_snapshot_id` and `stock_count_id` is set).
    """

    __tablename__ = "recommendations"

    model_run_id: Mapped[str] = mapped_column(ForeignKey("model_runs.id"), primary_key=True)
    series_id: Mapped[str] = mapped_column(ForeignKey("series.id"), primary_key=True)
    lead_time_days: Mapped[int] = mapped_column(Integer, primary_key=True)
    service_level_bp: Mapped[int] = mapped_column(Integer, primary_key=True)
    inventory_snapshot_id: Mapped[int | None] = mapped_column(
        ForeignKey("inventory_snapshots.id"), nullable=True
    )
    calibration_entry_id: Mapped[int | None] = mapped_column(
        ForeignKey("calibration_entries.id"), nullable=True
    )
    review_days: Mapped[int] = mapped_column(Integer)
    case_pack: Mapped[int] = mapped_column(Integer)
    segment: Mapped[str] = mapped_column(String(20))
    calibration_status: Mapped[str] = mapped_column(String(20))
    expected_demand_lead_time: Mapped[float] = mapped_column(Float)
    expected_demand_protection_window: Mapped[float] = mapped_column(Float)
    safety_stock: Mapped[float] = mapped_column(Float)
    order_up_to_level: Mapped[float] = mapped_column(Float)
    inventory_position: Mapped[float] = mapped_column(Float)
    order_quantity_raw: Mapped[float] = mapped_column(Float)
    order_quantity: Mapped[float] = mapped_column(Float)
    days_of_cover: Mapped[float | None] = mapped_column(Float, nullable=True)
    breakdown: Mapped[dict[str, Any]] = mapped_column(JSON)
    # supply planner only (NULL for grid-planner lines)
    planner: Mapped[str] = mapped_column(String(10), server_default="grid")
    supplier_id: Mapped[str | None] = mapped_column(
        ForeignKey("suppliers.supplier_id"), nullable=True
    )
    moq: Mapped[float | None] = mapped_column(Float, nullable=True)
    unit_cost: Mapped[float | None] = mapped_column(Float, nullable=True)
    order_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    stock_count_id: Mapped[int | None] = mapped_column(ForeignKey("stock_counts.id"), nullable=True)
    open_orders_import_id: Mapped[str | None] = mapped_column(
        ForeignKey("catalog_imports.id"), nullable=True
    )
    # supply planner only: M0 rule-based, M1 provisional, M2 validated on this dataset; and
    # whether the stock position can be trusted ("ok") or the item should be counted first
    mode: Mapped[str | None] = mapped_column(String(4), nullable=True)
    stock_check: Mapped[str | None] = mapped_column(String(20), nullable=True)


ITEM_STATUSES = ("active", "discontinued")
ALIAS_REASONS = ("renamed", "merged", "supplier_code", "other")
CATALOG_KINDS = (
    "items",
    "item-aliases",
    "suppliers",
    "supplier-items",
    "open-orders",
    "stock-counts",
)


class CatalogImport(Base):
    """One accepted catalog or supply file, with its validation report (append-only)."""

    __tablename__ = "catalog_imports"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    kind: Mapped[str] = mapped_column(String(20))
    file_name: Mapped[str] = mapped_column(String(120))
    content_sha256: Mapped[str] = mapped_column(String(64))
    n_rows: Mapped[int] = mapped_column(Integer)
    report: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class CatalogItem(Base):
    """An item the shop sells, in its canonical unit (piece, kg or l)."""

    __tablename__ = "catalog_items"

    item_id: Mapped[str] = mapped_column(String(60), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    unit: Mapped[str] = mapped_column(String(10), server_default="piece")
    dept_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    cat_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    status: Mapped[str] = mapped_column(String(20), server_default="active")
    # optional shop rule for items without a forecast-based quantity (mode M0): order up to
    # max_stock when the stock position is at or below min_stock
    min_stock: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_stock: Mapped[float | None] = mapped_column(Float, nullable=True)
    import_id: Mapped[str] = mapped_column(ForeignKey("catalog_imports.id"))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ItemAlias(Base):
    """An old, merged or supplier code that stands for a catalog item (never a chain)."""

    __tablename__ = "item_aliases"

    alias_code: Mapped[str] = mapped_column(String(60), primary_key=True)
    item_id: Mapped[str] = mapped_column(ForeignKey("catalog_items.item_id"), index=True)
    reason: Mapped[str] = mapped_column(String(20), server_default="renamed")
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    import_id: Mapped[str] = mapped_column(ForeignKey("catalog_imports.id"))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class Supplier(Base):
    """A supplier with its default terms."""

    __tablename__ = "suppliers"

    supplier_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    currency: Mapped[str | None] = mapped_column(String(3), nullable=True)
    min_order_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    default_lead_time_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    order_weekdays: Mapped[str | None] = mapped_column(String(30), nullable=True)
    import_id: Mapped[str] = mapped_column(ForeignKey("catalog_imports.id"))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ItemSupplier(Base):
    """What one supplier offers for one item: pack size, MOQ, cost and lead time.

    Quantities are in the item's catalog unit; cost is per unit, in the supplier's currency.
    """

    __tablename__ = "item_suppliers"

    item_id: Mapped[str] = mapped_column(ForeignKey("catalog_items.item_id"), primary_key=True)
    supplier_id: Mapped[str] = mapped_column(ForeignKey("suppliers.supplier_id"), primary_key=True)
    supplier_sku: Mapped[str | None] = mapped_column(String(60), nullable=True)
    pack_size: Mapped[float] = mapped_column(Float, server_default="1")
    moq: Mapped[float] = mapped_column(Float, server_default="0")
    unit_cost: Mapped[float | None] = mapped_column(Float, nullable=True)
    lead_time_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    preferred: Mapped[bool] = mapped_column(Boolean, server_default="0")
    import_id: Mapped[str] = mapped_column(ForeignKey("catalog_imports.id"))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class OpenOrderLine(Base):
    """One line of an open-orders snapshot; the snapshot with the newest `as_of_day` is current."""

    __tablename__ = "open_order_lines"
    __table_args__ = (
        UniqueConstraint("import_id", "order_ref", "store_id", "item_id"),
        Index("ix_open_order_lines_as_of", "as_of_day", "import_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    import_id: Mapped[str] = mapped_column(ForeignKey("catalog_imports.id"))
    as_of_day: Mapped[date] = mapped_column(Date)
    order_ref: Mapped[str] = mapped_column(String(60))
    supplier_id: Mapped[str] = mapped_column(ForeignKey("suppliers.supplier_id"))
    store_id: Mapped[str] = mapped_column(ForeignKey("stores.id"))
    item_id: Mapped[str] = mapped_column(ForeignKey("catalog_items.item_id"), index=True)
    qty_ordered: Mapped[float] = mapped_column(Float)
    qty_received: Mapped[float] = mapped_column(Float, server_default="0")
    order_day: Mapped[date | None] = mapped_column(Date, nullable=True)
    expected_day: Mapped[date | None] = mapped_column(Date, nullable=True)


class StockCount(Base):
    """A dated on-hand count of one item in one store (append-only)."""

    __tablename__ = "stock_counts"
    __table_args__ = (Index("ix_stock_counts_key", "store_id", "item_id", "counted_on"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    import_id: Mapped[str] = mapped_column(ForeignKey("catalog_imports.id"))
    store_id: Mapped[str] = mapped_column(ForeignKey("stores.id"))
    item_id: Mapped[str] = mapped_column(ForeignKey("catalog_items.item_id"))
    counted_on: Mapped[date] = mapped_column(Date)
    on_hand: Mapped[float] = mapped_column(Float)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


IMMUTABLE: tuple[type[Base], ...] = (
    ModelRun,
    SeriesFit,
    Forecast,
    CalibrationEntry,
    Recommendation,
    InventorySnapshot,
    CatalogImport,
    OpenOrderLine,
    StockCount,
)


class ImmutableRecordError(RuntimeError):
    """An attempt to change or delete a run, a run's output, a stock record or an import."""


def _refuse(mapper: Mapper[Any], connection: Any, target: Any) -> None:
    raise ImmutableRecordError(f"{type(target).__name__} rows are immutable once written")


for _model in IMMUTABLE:
    event.listen(_model, "before_update", _refuse)
    event.listen(_model, "before_delete", _refuse)
