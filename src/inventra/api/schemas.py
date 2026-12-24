"""Response and request models. All timestamps are returned as timezone-aware UTC."""

from datetime import UTC, date, datetime
from typing import Annotated, Any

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
    case_pack: int = Field(default=1, ge=1, le=10_000)
    seed_demo_stock: bool = Field(
        default=False,
        description="write labelled demo stock (not a real count) for series without a count",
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
