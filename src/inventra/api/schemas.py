"""Response and request models. All timestamps are returned as timezone-aware UTC."""

from datetime import UTC, date, datetime
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field


def as_utc(value: datetime) -> datetime:
    """SQLite returns naive datetimes; they were stored as UTC."""
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


UtcDatetime = Annotated[datetime, AfterValidator(as_utc)]


class DatasetOut(BaseModel):
    """A loaded dataset (benchmark, client import or calibration reference)."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    origin: str
    source: str
    n_series: int
    first_day: date | None
    last_day: date | None
    scope_note: str
    loaded_at: UtcDatetime
    missing_day_policy: str | None = None
    closure_day_allowance: int | None = None
    max_missing_share: float | None = None
    column_mapping: dict[str, Any] | None = None
    content_sha256: str | None = None
    import_format: str | None = None
    import_options: dict[str, Any] | None = None


class DatasetDetail(DatasetOut):
    """A dataset with its import gap report."""

    gap_report: dict[str, Any] | None = None


class RunOut(BaseModel):
    """An immutable model run with its provenance."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    kind: str
    status: str
    model: str
    dataset_id: str
    cutoff_day: date | None = None
    horizon_days: int | None = None
    parent_forecast_run_id: str | None = None
    parent_calibration_run_id: str | None = None
    code_version: str
    config: dict[str, Any]
    metrics: dict[str, Any]
    error: str | None = None
    started_at: UtcDatetime
    finished_at: UtcDatetime


class SalesImportOut(BaseModel):
    """Result of a sales import."""

    dataset_id: str
    created: bool = Field(description="false when the same data and rules were imported before")
    n_series: int
    gap_report: dict[str, Any]


class SalesPreviewOut(BaseModel):
    """How the first rows of a sales file would be read. Nothing is saved."""

    saved: bool = False
    note: str
    format: str
    file: dict[str, Any] | None = None
    header: list[str]
    suggested_mapping: dict[str, str]
    mapping_used: dict[str, str] | None = None
    date_format_candidates: list[str] = Field(
        description="supported date formats that read every sampled date"
    )
    suggested_closed_weekdays: list[str] = Field(
        default_factory=list,
        description="weekdays without sales in at least 90% of their weeks in every store "
        "(whole file); send as closed_weekdays to apply",
    )
    closed_weekdays_by_store: dict[str, list[str]] = Field(default_factory=dict)
    suggested_return_bill_prefix: str | None = Field(
        default=None,
        description="leading letters shared by every fully negative bill (whole file); send as "
        "return_bill_prefix to apply",
    )
    sample: list[dict[str, Any]]
    errors: list[dict[str, Any]]
    day_assignment: dict[str, Any] | None = None
    lines: dict[str, Any] | None = None


class StockImportOut(BaseModel):
    """Result of a stock import."""

    dataset_id: str
    rows: int
    source: str = "import"


class CalibrationImportOut(BaseModel):
    """Result of a calibration import."""

    calibration_run_id: str
    dataset_id: str


class ForecastJobIn(BaseModel):
    """Start a forecast + recommendation job."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(min_length=1, max_length=64)
    calibration_run_id: str | None = Field(
        default=None, description="defaults to the newest calibration run"
    )
    case_pack: int = Field(
        default=1, ge=1, le=10_000, description="grid planner only; the supply planner uses packs"
    )
    seed_demo_stock: bool = Field(
        default=False,
        description="write labelled demo stock (not a real count) for series without a count",
    )
    planner: Literal["grid", "supply"] = Field(
        default="grid",
        description="grid: every calibrated lead time and service level with case_pack; supply: "
        "each item's supplier terms, stock counts and open orders at service_level",
    )
    service_level: float = Field(
        default=0.95,
        gt=0.0,
        lt=1.0,
        description="supply planner only; must be a service level of the calibration run",
    )
    validation_run_id: str | None = Field(
        default=None,
        description="supply planner only; defaults to the dataset's newest validation run, "
        "whose validated cells give mode M2",
    )
    monitoring_run_id: str | None = Field(
        default=None,
        description="supply planner only; defaults to the dataset's newest monitoring run, "
        "whose demoted cells stay out of M2",
    )


class ValidationJobIn(BaseModel):
    """Validate the served model's lead-time uncertainty on one dataset's own history."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(min_length=1, max_length=64)


class MonitoringJobIn(BaseModel):
    """Score earlier supply-planner lines against a dataset with newer sales."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(
        min_length=1, max_length=64, description="the dataset with the newer sales"
    )
    recommendation_run_ids: list[str] | None = Field(
        default=None,
        max_length=200,
        description="supply-planner runs to score; defaults to every one made before the "
        "dataset's last sales day",
    )


class JobOut(BaseModel):
    """A background job as this process remembers it."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    kind: str
    dataset_id: str
    status: str
    created_at: UtcDatetime
    finished_at: UtcDatetime | None = None
    result: dict[str, Any]
    error: str | None = None


class CatalogImportOut(BaseModel):
    """An accepted catalog or supply file and its validation report."""

    import_id: str
    kind: str
    report: dict[str, Any] = Field(
        description="what was read, with n_inserted, n_updated and n_unchanged rows"
    )
    file_name: str | None = None
    content_sha256: str | None = None
    created_at: UtcDatetime | None = None


class CatalogPreviewOut(BaseModel):
    """How the first rows of a catalog or supply file would be read. Nothing is saved."""

    saved: bool = False
    kind: str
    note: str
    suggested_mapping: dict[str, str]
    mapping_used: dict[str, str] | None = None
    sample: list[dict[str, Any]]
    report: dict[str, Any] | None = None
    errors: list[dict[str, Any]]


class CatalogItemOut(BaseModel):
    """A catalog item."""

    model_config = ConfigDict(from_attributes=True)

    item_id: str
    name: str
    unit: str
    dept_id: str | None = None
    cat_id: str | None = None
    status: str
    min_stock: float | None = None
    max_stock: float | None = None
    updated_at: UtcDatetime


class SupplierOut(BaseModel):
    """A supplier and its default terms."""

    model_config = ConfigDict(from_attributes=True)

    supplier_id: str
    name: str
    currency: str | None = None
    min_order_value: float | None = None
    default_lead_time_days: int | None = None
    order_weekdays: str | None = None
    updated_at: UtcDatetime


class ItemDetailOut(BaseModel):
    """An item with its aliases, supply terms, current open orders and latest counts."""

    item_id: str
    name: str
    unit: str
    dept_id: str | None = None
    cat_id: str | None = None
    status: str
    aliases: list[dict[str, Any]]
    suppliers: list[dict[str, Any]] = Field(
        description="supply terms, preferred first; effective_lead_time_days falls back to the "
        "supplier's default"
    )
    open_orders: dict[str, Any] = Field(
        description="lines of the current snapshot (newest as_of_day) for this item"
    )
    stock_counts: list[dict[str, Any]] = Field(description="the latest count in each store")


class SignInIn(BaseModel):
    """Sign in to the web app with the API key."""

    model_config = ConfigDict(extra="forbid")

    api_key: str = Field(min_length=1, max_length=512)


class SessionOut(BaseModel):
    """A web session: send `csrf_token` as X-CSRF-Token on every request that changes data."""

    signed_in: bool = True
    csrf_token: str
    expires_at: UtcDatetime


class PlanLineOut(BaseModel):
    """One order-list row of a recommendation run (the same fields as orders.csv, as JSON)."""

    model_config = ConfigDict(extra="allow")

    series_id: str
    store_id: str
    item_id: str
    status: str
    warnings: list[str] = Field(default_factory=list)


class PlanLinesOut(BaseModel):
    """A recommendation run's order list for one setting."""

    run_id: str
    planner: str
    dataset_id: str
    service_level: float
    lead_time_days: int | None = Field(description="grid runs only")
    settings: list[dict[str, Any]] = Field(description="every (lead time, service level) stored")
    lines: list[PlanLineOut]


class SeriesDetailOut(BaseModel):
    """One series of a recommendation run: its lines with the full breakdown, the forecast and
    recent recorded sales (for the chart)."""

    run_id: str
    series_id: str
    store_id: str
    item_id: str
    unit: str
    item_name: str | None = None
    lines: list[dict[str, Any]]
    skipped_reason: str | None = None
    forecast: list[dict[str, Any]] = Field(description="day and forecast_mean")
    history: list[dict[str, Any]] = Field(
        description="day, units (null when the day is missing) and day_status"
    )
    closed_weekdays: list[str] = Field(default_factory=list)
