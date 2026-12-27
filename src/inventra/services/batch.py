"""Batch serving pipeline: load data, import calibration, forecast, seed demo stock, recommend.

Every run is written in **one transaction**: the `model_runs` row (already in its final
"succeeded" state) and every row that references it. A reader therefore sees either the whole
run or nothing. If anything fails, the transaction rolls back and a separate "failed" run is
recorded with the error, and no partial output is kept. Runs are immutable afterwards. That is
enforced in the application (ORM events), not by the database.

Provenance on every run: dataset hash, code version (git commit, plus "-dirty" when tracked or
untracked files differ, falling back to INVENTRA_BUILD_SHA inside containers), library versions,
model name, configuration, cutoff and parent runs.

Datasets are either the M5 benchmark sample or client imports. Imported datasets may contain
missing days (NULL units with a `day_status`); these are masked in fitting and never treated as
zero demand. Lead-time calibration was measured on the M5 sample. For any other dataset it is
labelled "transferred": not validated on that data. Serving uses Kalman LL+S7, the default
of `models.selection`; LightGBM and the other offline models are not served.
"""

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import insert, select
from sqlalchemy.orm import Session, sessionmaker

import inventra
from inventra.config import PipelineConfig, Settings
from inventra.db import repository
from inventra.db.migrate import upgrade
from inventra.db.models import (
    CALIBRATION_STATUSES,
    CalendarDay,
    CalibrationEntry,
    DailySales,
    Dataset,
    Forecast,
    InventorySnapshot,
    ModelRun,
    Product,
    Recommendation,
    Series,
    SeriesFit,
    SeriesPrice,
    Store,
)
from inventra.db.session import make_engine, session_factory, transaction
from inventra.db.sparse import decode, encode
from inventra.evaluation.masks import FoldMasks, history_frame, training_flags
from inventra.evaluation.segments import segments_at_cutoff
from inventra.evaluation.splits import Fold
from inventra.ingest.sales import WEEKDAYS
from inventra.inventory import planner
from inventra.inventory.planner import (
    MISMATCH_SHARE,
    MISMATCH_UNITS,
    STOCK_MAX_AGE_DAYS,
    UncertaintyCell,
)
from inventra.inventory.policy import ASSUMPTIONS, recommend
from inventra.models.kalman import Fit, forecast_moments, make_kalman
from inventra.models.selection import ModelSelection
from inventra.services import catalog

HORIZON = 28
REVIEW_DAYS = 7
DEMO_STOCK_DAYS = 7
DEMO_STOCK_WINDOW = 28
MIN_OBSERVED_DAYS = 56
SCOPE_NOTE = (
    "M5 Forecasting - Accuracy sample: 500 series from stores CA_1, TX_1 and WI_1, equal "
    "allocation per store x category x pattern stratum (not population-weighted); recorded "
    "sales are stockout-censored demand."
)
INSERT_CHUNK = 50_000
LIBRARIES = ("numpy", "pandas", "sqlalchemy", "pydantic", "pandera")
DEMO_SOURCE = "demo-simulated"


def code_version() -> str:
    """Git commit of the package's repository (with -dirty on any change) plus package version.

    Inside a container without git, INVENTRA_BUILD_SHA (set at build time) is used.
    """
    root = Path(inventra.__file__).resolve().parents[2]
    try:
        sha = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        label = f"{sha}{'-dirty' if dirty else ''}"
    except (OSError, subprocess.CalledProcessError):
        label = os.environ.get("INVENTRA_BUILD_SHA", "unknown")
    return f"{label}+inventra-{inventra.__version__}"


def library_versions() -> dict[str, str]:
    """Versions of the libraries that affect numerical results."""
    out = {}
    for name in LIBRARIES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "missing"
    return out


def _now() -> datetime:
    """Timezone-aware UTC now. SQLite returns stored values without a zone; they are UTC."""
    return datetime.now(UTC)


def _peak_rss_mib() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(peak / 2**20 if sys.platform == "darwin" else peak / 2**10)


def to_bp(service_level: float) -> int:
    """Service level as integer basis points (0.95 -> 9500)."""
    return round(service_level * 10_000)


@contextmanager
def _run_guard(
    factory: sessionmaker[Session], failed_run: Callable[[str], ModelRun | None]
) -> Iterator[None]:
    """On any error, record a failed run (in its own transaction) when possible, then re-raise."""
    try:
        yield
    except Exception as exc:
        record = failed_run(f"{type(exc).__name__}: {exc}")
        if record is not None:
            with transaction(factory) as session:
                session.add(record)
        raise


# --- reference data ------------------------------------------------------------------------


def _stored_units(value: float) -> int | float | None:
    """NaN as NULL; whole numbers as Python ints, fractional ones as floats."""
    if np.isnan(value):
        return None
    return int(value) if float(value).is_integer() else float(value)


def _dense_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """A panel in the column layout of `inventra.db.sparse.encode`."""
    n = len(panel)

    def column(name: str, default: Any) -> Any:
        return panel[name] if name in panel else np.full(n, default, dtype=object)

    def numbers(values: Any) -> np.ndarray:
        return np.asarray(pd.to_numeric(values, errors="coerce"), dtype=np.float64)

    return pd.DataFrame(
        {
            "series_id": panel["id"].astype(str).to_numpy(),
            "store_id": panel["store_id"].astype(str).to_numpy(),
            "day": pd.to_datetime(panel["date"]).to_numpy(),
            "d_num": panel["d_num"].astype(int).to_numpy(),
            "units": numbers(panel["sales"]),
            "returns_units": numbers(column("returns_units", np.nan)),
            "day_status": np.asarray(column("day_status", "observed")).astype(str),
            "sell_price": numbers(column("sell_price", np.nan)),
            "snap": panel["snap"].astype(int).to_numpy() if "snap" in panel else np.zeros(n),
            "event_name": [None if pd.isna(e) else str(e) for e in column("event_name_1", None)],
        }
    )


def _sales_records(sales: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {
            "series_id": sid,
            "day": day,
            "d_num": int(d_num),
            "units": _stored_units(units),
            "returns_units": _stored_units(returns),
            "day_status": str(status),
        }
        for sid, day, d_num, units, returns, status in sales.itertuples(index=False, name=None)
    ]


def _price_records(prices: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {"series_id": sid, "from_day": day, "price": None if np.isnan(p) else float(p)}
        for sid, day, p in prices.itertuples(index=False, name=None)
    ]


def _calendar_records(calendar: pd.DataFrame, dataset_id: str) -> list[dict[str, Any]]:
    return [
        {
            "dataset_id": dataset_id,
            "store_id": store,
            "day": day,
            "snap": int(snap),
            "event_name": None if pd.isna(event) else str(event),
        }
        for store, day, snap, event in calendar.itertuples(index=False, name=None)
    ]


def _insert_chunks(session: Session, table: Any, records: list[dict[str, Any]]) -> None:
    for start in range(0, len(records), INSERT_CHUNK):
        session.execute(insert(table), records[start : start + INSERT_CHUNK])


def load_dataset(
    factory: sessionmaker[Session],
    panel: pd.DataFrame,
    dataset_hash: str,
    source: str,
    *,
    origin: str = "benchmark",
    metadata: dict[str, Any] | None = None,
) -> str:
    """Load stores, products, series and daily sales for a validated panel (idempotent).

    `panel` needs id, item_id, dept_id, cat_id, store_id, state_id, d_num, date and sales;
    optional sell_price, snap, event_name_1, day_status, unit (per series; default "piece") and
    returns_units. Missing days have NaN sales.
    Stores and products are shared across datasets (inserted only if new); series ids must be
    unique to the dataset. Sales are stored compactly (`inventra.db.sparse`); `panel_from_db`
    returns them densified again.
    """
    meta = metadata or {}
    with transaction(factory) as session:
        if session.get(Dataset, dataset_hash) is not None:
            return dataset_hash
        ids = panel.groupby("id", observed=True).first()
        compact = encode(_dense_frame(panel))
        session.add(
            Dataset(
                id=dataset_hash,
                source=source,
                n_series=len(ids),
                first_day=pd.Timestamp(panel["date"].min()).date(),
                last_day=pd.Timestamp(panel["date"].max()).date(),
                scope_note=meta.get("scope_note", SCOPE_NOTE),
                loaded_at=_now(),
                origin=origin,
                missing_day_policy=meta.get("missing_day_policy"),
                closure_day_allowance=meta.get("closure_day_allowance"),
                max_missing_share=meta.get("max_missing_share"),
                column_mapping=meta.get("column_mapping"),
                gap_report=meta.get("gap_report"),
                content_sha256=meta.get("content_sha256"),
                import_format=meta.get("import_format"),
                import_options=meta.get("import_options"),
                implicit_zero_status=compact.implicit_zero_status,
                first_d_num=compact.first_d_num,
            )
        )
        stores = ids[["store_id", "state_id"]].astype(str).drop_duplicates("store_id")
        known_stores = set(
            session.scalars(select(Store.id).where(Store.id.in_(stores["store_id"].tolist())))
        )
        new_stores = [
            {"id": s, "state": t}
            for s, t in stores.itertuples(index=False)
            if s not in known_stores
        ]
        if new_stores:
            session.execute(insert(Store), new_stores)
        products = ids[["item_id", "dept_id", "cat_id"]].astype(str).drop_duplicates("item_id")
        known_products = set(
            session.scalars(select(Product.id).where(Product.id.in_(products["item_id"].tolist())))
        )
        new_products = [
            {"id": i, "dept_id": d, "cat_id": c}
            for i, d, c in products.itertuples(index=False)
            if i not in known_products
        ]
        if new_products:
            session.execute(insert(Product), new_products)
        session.execute(
            insert(Series),
            [
                {
                    "id": str(sid),
                    "product_id": str(r.item_id),
                    "store_id": str(r.store_id),
                    "dataset_id": dataset_hash,
                    "unit": str(r.unit) if "unit" in ids else "piece",
                    "first_day": compact.first_days[str(sid)],
                }
                for sid, r in ids.iterrows()
            ],
        )
        _insert_chunks(session, DailySales, _sales_records(compact.sales))
        _insert_chunks(session, SeriesPrice, _price_records(compact.prices))
        _insert_chunks(session, CalendarDay, _calendar_records(compact.calendar, dataset_hash))
    return dataset_hash


def panel_from_db(session: Session, dataset_id: str, cutoff: date | None = None) -> pd.DataFrame:
    """Rebuild the dense panel (days up to `cutoff`); missing days have NaN sales."""
    columns = [
        "id",
        "date",
        "d_num",
        "sales",
        "sell_price",
        "snap",
        "day_status",
        "store_id",
        "state_id",
        "dept_id",
        "cat_id",
        "item_id",
    ]
    dataset = session.get(Dataset, dataset_id)
    series = session.execute(
        select(
            Series.id,
            Series.store_id,
            Series.first_day,
            Store.state,
            Product.dept_id,
            Product.cat_id,
            Product.id,
        )
        .join(Store, Store.id == Series.store_id)
        .join(Product, Product.id == Series.product_id)
        .where(Series.dataset_id == dataset_id)
    ).all()
    if dataset is None or dataset.first_day is None or dataset.last_day is None or not series:
        return pd.DataFrame({c: pd.Series(dtype=object) for c in columns})
    in_dataset = select(Series.id).where(Series.dataset_id == dataset_id)
    sales_query = select(
        DailySales.series_id,
        DailySales.day,
        DailySales.d_num,
        DailySales.units,
        DailySales.returns_units,
        DailySales.day_status,
    ).where(DailySales.series_id.in_(in_dataset))
    price_query = select(SeriesPrice.series_id, SeriesPrice.from_day, SeriesPrice.price).where(
        SeriesPrice.series_id.in_(in_dataset)
    )
    calendar_query = select(
        CalendarDay.store_id, CalendarDay.day, CalendarDay.snap, CalendarDay.event_name
    ).where(CalendarDay.dataset_id == dataset_id)
    if cutoff is not None:
        sales_query = sales_query.where(DailySales.day <= cutoff)
        price_query = price_query.where(SeriesPrice.from_day <= cutoff)
        calendar_query = calendar_query.where(CalendarDay.day <= cutoff)
    dense = decode(
        sales=pd.DataFrame(
            session.execute(sales_query).all(),
            columns=["series_id", "day", "d_num", "units", "returns_units", "day_status"],
        ),
        prices=pd.DataFrame(
            session.execute(price_query).all(), columns=["series_id", "from_day", "price"]
        ),
        calendar=pd.DataFrame(
            session.execute(calendar_query).all(),
            columns=["store_id", "day", "snap", "event_name"],
        ),
        first_days={sid: first for sid, _, first, *_ in series},
        stores={sid: store for sid, store, *_ in series},
        implicit_zero_status=dataset.implicit_zero_status or "observed",
        first_day=dataset.first_day,
        last_day=dataset.last_day,
        first_d_num=dataset.first_d_num if dataset.first_d_num is not None else 1,
        cutoff=cutoff,
    )
    if dense.empty:
        return pd.DataFrame({c: pd.Series(dtype=object) for c in columns})
    attrs = pd.DataFrame(
        [(sid, state, dept, cat, item) for sid, _, _, state, dept, cat, item in series],
        columns=["series_id", "state_id", "dept_id", "cat_id", "item_id"],
    )
    frame = dense.merge(attrs, on="series_id", how="left", sort=False)
    frame = frame.rename(columns={"series_id": "id", "day": "date", "units": "sales"})
    frame = frame[columns]
    frame["date"] = pd.to_datetime(frame["date"]).astype("datetime64[ns]")
    frame["sales"] = pd.to_numeric(frame["sales"], errors="coerce").astype("float64")
    frame["sell_price"] = pd.to_numeric(frame["sell_price"], errors="coerce").astype("float32")
    return frame.sort_values(["id", "d_num"], kind="stable").reset_index(drop=True)


def closed_weekdays_of(session: Session, dataset_id: str) -> tuple[int, ...]:
    """The dataset's declared closing weekdays (Monday = 0), empty when none were declared."""
    dataset = session.get(Dataset, dataset_id)
    names = ((dataset.import_options or {}) if dataset is not None else {}).get("closed_weekdays")
    return tuple(sorted(WEEKDAYS.index(n) for n in names or ()))


def has_missing_days(session: Session, dataset_id: str) -> bool:
    """Whether any day of the dataset is missing (NULL units), stored or implied pre-launch."""
    in_dataset = select(Series.id).where(Series.dataset_id == dataset_id)
    stored = (
        select(DailySales.series_id)
        .where(DailySales.series_id.in_(in_dataset), DailySales.units.is_(None))
        .limit(1)
    )
    if session.execute(stored).first() is not None:
        return True
    dataset = session.get(Dataset, dataset_id)
    if dataset is None or dataset.first_day is None:
        return False
    late = (
        select(Series.id)
        .where(
            Series.dataset_id == dataset_id,
            (Series.first_day.is_(None)) | (Series.first_day > dataset.first_day),
        )
        .limit(1)
    )
    return session.execute(late).first() is not None


# --- calibration -----------------------------------------------------------------------------


class CalibrationRecord(BaseModel):
    """One calibration entry: format 1 (the Step 6 study) or format 2 (`inventory.windows`).

    Format-1 entries have no `window_days` (it is L + R) and are anchors.
    """

    model_config = ConfigDict(extra="ignore")

    model: str = Field(min_length=1, max_length=60)
    segment: str = Field(min_length=1, max_length=20)
    lead_time_days: int = Field(ge=0, le=365)
    review_days: int = Field(ge=1, le=365)
    service_level: float = Field(gt=0.0, lt=1.0)
    error_quantile: float
    status: Literal["validated", "not_validated", "not_checked"]
    overall_coverage: float | None = None
    segment_coverage: float | None = None
    n_calibration_windows: int = Field(ge=0)
    window_days: int | None = Field(default=None, ge=1, le=730)
    kind: Literal["anchor", "interpolated"] = "anchor"
    n_origins: int | None = Field(default=None, ge=0)

    @property
    def window(self) -> int:
        """W = L + R."""
        return self.lead_time_days + self.review_days


class CalibrationPayload(BaseModel):
    """A calibration export file."""

    model_config = ConfigDict(extra="ignore")

    format_version: Literal[1, 2] = 1
    dataset_hash: str = Field(min_length=1, max_length=64)
    source: str | None = None
    rule: dict[str, Any] | None = None
    scope: str | None = None
    entries: list[CalibrationRecord] = Field(min_length=1)


def import_calibration(
    factory: sessionmaker[Session], path: Path, dataset_id: str | None = None
) -> str:
    """Import a calibration export file (see `import_calibration_bytes`)."""
    return import_calibration_bytes(factory, path.read_bytes(), path.name, dataset_id)


def import_calibration_bytes(
    factory: sessionmaker[Session], raw: bytes, name: str, dataset_id: str | None = None
) -> str:
    """Import a validated calibration export as an immutable calibration run.

    The run belongs to the dataset the calibration was measured on (the export's
    `dataset_hash`). If that dataset is not loaded, a "calibration-reference" dataset record is
    created for it. Passing `dataset_id` asserts which dataset is expected. The file's SHA-256
    is recorded in the run configuration.
    """
    started = _now()
    run_id = str(uuid.uuid4())
    state: dict[str, Any] = {"dataset": None, "config": {"source_file": name}}

    def failed(error: str) -> ModelRun | None:
        if state["dataset"] is None:
            return None
        return ModelRun(
            id=str(uuid.uuid4()),
            kind="calibration",
            status="failed",
            model="unknown",
            dataset_id=state["dataset"],
            code_version=code_version(),
            config=state["config"],
            metrics={},
            error=error,
            started_at=started,
            finished_at=_now(),
        )

    with factory() as session:
        if dataset_id is not None and session.get(Dataset, dataset_id) is not None:
            state["dataset"] = dataset_id

    with _run_guard(factory, failed):
        state["config"]["source_sha256"] = hashlib.sha256(raw).hexdigest()
        payload = CalibrationPayload.model_validate_json(raw)
        if dataset_id is not None and payload.dataset_hash != dataset_id:
            raise ValueError("calibration export was produced for a different dataset")
        keys = {
            (e.model, e.segment, e.lead_time_days, to_bp(e.service_level)) for e in payload.entries
        }
        if len(keys) != len(payload.entries):
            raise ValueError("calibration export has duplicate (model, segment, L, alpha) entries")
        if any(e.window_days not in (None, e.window) for e in payload.entries):
            raise ValueError("calibration export has window_days that differ from L + R")
        models = sorted({e.model for e in payload.entries})
        config = {
            **state["config"],
            "format_version": payload.format_version,
            "source": payload.source,
            "rule": payload.rule,
            "libraries": library_versions(),
        }
        with transaction(factory) as session:
            if session.get(Dataset, payload.dataset_hash) is None:
                session.add(
                    Dataset(
                        id=payload.dataset_hash,
                        source="calibration reference (dataset not loaded)",
                        n_series=0,
                        first_day=None,
                        last_day=None,
                        scope_note=payload.scope or "",
                        loaded_at=_now(),
                        origin="calibration-reference",
                    )
                )
                session.flush()
            session.add(
                ModelRun(
                    id=run_id,
                    kind="calibration",
                    status="succeeded",
                    model=",".join(models),
                    dataset_id=payload.dataset_hash,
                    code_version=code_version(),
                    config=config,
                    metrics={
                        "n_entries": len(payload.entries),
                        "kind_counts": {
                            k: sum(e.kind == k for e in payload.entries)
                            for k in ("anchor", "interpolated")
                        },
                        "status_counts": {
                            s: sum(e.status == s for e in payload.entries)
                            for s in CALIBRATION_STATUSES
                        },
                        "scope": payload.scope,
                    },
                    started_at=started,
                    finished_at=_now(),
                )
            )
            session.flush()
            session.execute(
                insert(CalibrationEntry),
                [
                    {
                        "model_run_id": run_id,
                        "model": e.model,
                        "segment": e.segment,
                        "lead_time_days": e.lead_time_days,
                        "review_days": e.review_days,
                        "service_level_bp": to_bp(e.service_level),
                        "error_quantile": e.error_quantile,
                        "status": e.status,
                        "overall_coverage": e.overall_coverage,
                        "segment_coverage": e.segment_coverage,
                        "n_calibration_windows": e.n_calibration_windows,
                        "window_days": e.window,
                        "kind": e.kind,
                        "n_origins": e.n_origins,
                    }
                    for e in payload.entries
                ],
            )
    return run_id


# --- forecasting -----------------------------------------------------------------------------


def _observed_days_after_launch(panel: pd.DataFrame) -> pd.Series:
    """Per series: observed (non-missing) days from the first sale to the end."""
    ordered = panel.sort_values(["id", "d_num"], kind="stable")
    ids = ordered["id"].astype(str)
    sales = ordered["sales"].astype("float64")
    launched = (sales.fillna(0) > 0).astype(np.int64).groupby(ids).cumsum() > 0
    return (launched & sales.notna()).groupby(ids).sum().astype(int)


@dataclass(frozen=True)
class ServedFit:
    """The served model fitted on a panel, and its 28-day point forecasts from the panel's end."""

    model: Fit
    masks: FoldMasks
    point: NDArray[np.float64]
    segments: pd.DataFrame
    observed_days: pd.Series
    days: list[date]
    last_day: date
    closed_h: NDArray[np.bool_]
    unpriced: bool


def fit_served_model(
    panel: pd.DataFrame, config: PipelineConfig, closed_days: tuple[int, ...], name: str
) -> ServedFit:
    """Fit Kalman LL+S7 on every day of `panel` exactly as the forecast job does.

    Masked days (missing, probable stockout, unpriced when the dataset has prices) are skipped
    in fitting; forecasts are clipped at 0 and are 0 on the declared closing weekdays.
    """
    last_day = pd.Timestamp(panel["date"].max()).date()
    cutoff_num = int(panel["d_num"].max())
    fold = Fold("serve", "test", cutoff_num)
    flags = training_flags(panel, fold, config)
    unavailable = flags["is_unavailable"].to_numpy(dtype=bool)
    unpriced = bool(panel["sell_price"].isna().all())
    if unpriced:
        # No prices in the dataset: "unpriced" says nothing about availability here.
        unavailable = (
            flags["is_prelaunch"].to_numpy(dtype=bool)
            | flags["is_probable_stockout"].to_numpy(dtype=bool)
            | flags["sales"].isna().to_numpy()
        )
    masks = FoldMasks(
        train_unavailable=unavailable,
        train_probable_stockout=flags["is_probable_stockout"].to_numpy(dtype=bool),
        test_unavailable=np.zeros(0, dtype=bool),
    )
    history = history_frame(panel.drop(columns=["day_status"]), masks)
    model = make_kalman("ll_s7", "empirical").fit_for(history, name)
    means, _ = forecast_moments(model, HORIZON)
    point = np.clip(means, 0.0, None)
    segments = segments_at_cutoff(panel, cutoff_num).set_index("id")
    observed_days = _observed_days_after_launch(panel)
    days = [last_day + timedelta(days=h) for h in range(1, HORIZON + 1)]
    closed_h = np.array([d.weekday() in closed_days for d in days], dtype=bool)
    point[:, closed_h] = 0.0
    return ServedFit(
        model, masks, point, segments, observed_days, days, last_day, closed_h, unpriced
    )


def run_forecast(
    factory: sessionmaker[Session],
    dataset_id: str,
    config: PipelineConfig,
    cutoff: date | None = None,
    selection: ModelSelection | None = None,
) -> str:
    """Fit the served model on all history up to `cutoff` and store 28-day forecasts.

    Days that fall on the dataset's declared closing weekdays (`closed_weekdays` at import) are
    forecast as 0: the shop does not trade then, so nothing can sell.
    """
    selection = selection or ModelSelection()
    with factory() as session:
        selection.check_supported(has_missing_days=has_missing_days(session, dataset_id))
    if selection.models_in_use() != ["kalman_ll_s7"]:
        raise NotImplementedError("batch serving currently supports only the Kalman LL+S7 default")
    started = _now()
    clock = time.perf_counter()
    run_id = str(uuid.uuid4())
    run_config: dict[str, Any] = {
        "selection": selection.model_dump(),
        "variant": "ll_s7",
        "intervals": "none stored (daily bands are not served as safety stock)",
        "missing_days": "masked in fitting, never treated as zero demand",
        "stockout_mask": {
            "min_run": config.stockout_min_run,
            "prob_threshold": config.stockout_prob_threshold,
            "window_days": config.rate_window_days,
        },
        "libraries": library_versions(),
    }

    def failed(error: str) -> ModelRun:
        return ModelRun(
            id=str(uuid.uuid4()),
            kind="forecast",
            status="failed",
            model="kalman_ll_s7",
            dataset_id=dataset_id,
            cutoff_day=cutoff,
            horizon_days=HORIZON,
            code_version=code_version(),
            config=run_config,
            metrics={},
            error=error,
            started_at=started,
            finished_at=_now(),
        )

    with _run_guard(factory, failed):
        with factory() as session:
            panel = panel_from_db(session, dataset_id, cutoff)
        if panel.empty:
            raise ValueError("no sales history up to the cutoff")
        with factory() as session:
            closed_days = closed_weekdays_of(session, dataset_id)
        if closed_days:
            run_config["closed_weekdays"] = {
                "days": [WEEKDAYS[d] for d in closed_days],
                "forecast": "0 on these weekdays (declared at import)",
            }
        served = fit_served_model(panel, config, closed_days, run_id)
        if served.unpriced:
            run_config["unpriced_mask"] = "not applied (dataset has no prices)"
        model, masks, point = served.model, served.masks, served.point
        segments, observed_days, days = served.segments, served.observed_days, served.days
        last_day, closed_h = served.last_day, served.closed_h
        fit_rows: list[dict[str, Any]] = []
        forecast_rows: list[dict[str, Any]] = []
        for i, series_id in enumerate(model.ids):
            seg = segments.loc[series_id]
            fit_rows.append(
                {
                    "model_run_id": run_id,
                    "series_id": str(series_id),
                    "segment": str(seg["segment"]),
                    "adi": None if pd.isna(seg["adi"]) else float(seg["adi"]),
                    "cv2": None if pd.isna(seg["cv2"]) else float(seg["cv2"]),
                    "params": {
                        "ratio_level": float(model.ratios[i, 0]),
                        "ratio_seasonal": float(model.ratios[i, 1]),
                        "sigma2": float(model.sigma2[i]),
                        "n_likelihood_days": int(model.n_used[i]),
                        "observed_days_after_launch": int(observed_days.get(str(series_id), 0)),
                    },
                }
            )
            forecast_rows.extend(
                {
                    "model_run_id": run_id,
                    "series_id": str(series_id),
                    "h": h + 1,
                    "day": days[h],
                    "mean": float(point[i, h]),
                }
                for h in range(HORIZON)
            )
        metrics = {
            "n_series": len(model.ids),
            "n_forecast_rows": len(forecast_rows),
            "masked_training_share": round(float(masks.train_unavailable.mean()), 6),
            "gap_day_share": round(
                float(panel["day_status"].isin(("store_gap", "item_gap", "trailing_gap")).mean()),
                6,
            ),
            "prelaunch_day_share": round(float((panel["day_status"] == "prelaunch").mean()), 6),
            "closed_day_share": round(float((panel["day_status"] == "closed").mean()), 6),
            "closed_forecast_days": int(closed_h.sum()),
            "segment_counts": {
                str(k): int(v) for k, v in segments["segment"].astype(str).value_counts().items()
            },
            "runtime_seconds": round(time.perf_counter() - clock, 2),
            "peak_rss_mib": round(_peak_rss_mib(), 1),
        }
        with transaction(factory) as session:
            session.add(
                ModelRun(
                    id=run_id,
                    kind="forecast",
                    status="succeeded",
                    model="kalman_ll_s7",
                    dataset_id=dataset_id,
                    cutoff_day=last_day,
                    horizon_days=HORIZON,
                    code_version=code_version(),
                    config=run_config,
                    metrics=metrics,
                    started_at=started,
                    finished_at=_now(),
                )
            )
            session.flush()
            session.execute(insert(SeriesFit), fit_rows)
            session.execute(insert(Forecast), forecast_rows)
    return run_id


# --- stock -----------------------------------------------------------------------------------


def seed_demo_stock(factory: sessionmaker[Session], dataset_id: str) -> int:
    """Deterministic, clearly labelled demo stock (not a real count).

    Idempotent per day, and never written for series that already have a real stock position
    (manual, imported or confirmed), so demo stock cannot override a real count.
    """
    with factory() as session:
        panel = panel_from_db(session, dataset_id)
        if panel.empty:
            return 0
        last_day = pd.Timestamp(panel["date"].max()).date()
        existing = session.scalars(
            select(InventorySnapshot.id)
            .join(Series, Series.id == InventorySnapshot.series_id)
            .where(
                Series.dataset_id == dataset_id,
                InventorySnapshot.source == DEMO_SOURCE,
                InventorySnapshot.as_of_day == last_day,
            )
        ).first()
        real = set(
            session.scalars(
                select(InventorySnapshot.series_id)
                .join(Series, Series.id == InventorySnapshot.series_id)
                .where(Series.dataset_id == dataset_id, InventorySnapshot.source != DEMO_SOURCE)
            )
        )
    if existing is not None:
        return 0
    recent = panel[panel["date"] > panel["date"].max() - pd.Timedelta(days=DEMO_STOCK_WINDOW)]
    mean = recent.groupby("id")["sales"].mean()
    note = (
        f"Deterministic demo stock, not a real count: {DEMO_STOCK_DAYS} days of mean daily "
        f"recorded sales over the {DEMO_STOCK_WINDOW} days to {last_day.isoformat()} "
        "(missing days excluded), rounded; nothing on order."
    )
    rows = [
        {
            "series_id": str(series_id),
            "on_hand": float(np.round(value * DEMO_STOCK_DAYS)),
            "on_order": 0.0,
            "source": DEMO_SOURCE,
            "as_of_day": last_day,
            "note": note,
            "created_at": _now(),
        }
        for series_id, value in mean.items()
        if pd.notna(value) and str(series_id) not in real
    ]
    if rows:
        with transaction(factory) as session:
            session.execute(insert(InventorySnapshot), rows)
    return len(rows)


# --- recommendations -------------------------------------------------------------------------

WARNINGS = {
    "validated": (),
    "not_validated": ("uncertainty not validated for this segment and service level",),
    "not_checked": ("uncertainty not checked at this service level (outside the validated set)",),
    "transferred": (
        "uncertainty calibrated on the M5 benchmark sample, not validated on this dataset",
    ),
}


SUPPLY_REASONS = (
    "unit_not_calibrated",
    "insufficient_history",
    "no_supplier_terms",
    "no_preferred_supplier",
    "no_lead_time",
    "lead_time_beyond_calibration",
    "no_stock_position",
)


MODE_NOTES = {
    "M0": "rule-based: the shop's own min/max stock, not a forecast",
    "M1": "provisional: the uncertainty is not validated on this dataset",
    "M2": "validated on this dataset",
}
RULE_BASED = "rule_based"


def _cells(entries: Sequence[CalibrationEntry]) -> dict[str, list[UncertaintyCell]]:
    cells: dict[str, list[UncertaintyCell]] = {}
    for e in entries:
        cells.setdefault(e.segment, []).append(
            UncertaintyCell(e.id, e.window_days, e.error_quantile, e.status, e.segment, e.kind)
        )
    return cells


def demoted_cells(run: ModelRun | None) -> set[tuple[str, int, int]]:
    """(segment, window, service level bp) cells a monitoring run took out of mode M2."""
    if run is None:
        return set()
    return {
        (str(c["segment"]), int(c["window_days"]), int(c["service_level_bp"]))
        for c in run.metrics.get("demoted", [])
    }


def _supply_plan(
    factory: sessionmaker[Session],
    run_id: str,
    forecast_run: ModelRun,
    calibration_run_id: str,
    transferred: bool,
    service_level_bp: int,
    min_observed_days: int,
    validation_run_id: str | None = None,
    monitoring_run_id: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The supply planner: one line per series from its supplier's terms (`inventory.planner`).

    Each line has a mode:

    - **M2** (validated on this dataset): the uncertainty cell for exactly this window was
      validated on this dataset's own history (the shop's validation run, or the benchmark's
      own calibration when the forecast is on the benchmark itself), and no monitoring run has
      taken that cell out of M2;
    - **M1** (provisional): any other calibrated uncertainty: transferred from the benchmark,
      borrowed from a longer window, or not validated;
    - **M0** (rule-based): too little history, a unit the calibration does not cover, or a
      window beyond every calibrated one. The quantity follows the item's min_stock/max_stock;
      without them the series is listed with its reason and gets no line.

    Whatever the mode, a count that disagrees with the previous count minus sales plus receipts
    (`planner.check_stock`) gives no quantity: the line says "count this item" and keeps the
    quantity it would have ordered. Demo stock or a count older than 14 days keeps the quantity
    with the warning "stock unverified".
    """
    with factory() as session:
        every = repository.calibration_entries(session, calibration_run_id, forecast_run.model)
        entries = [e for e in every if e.service_level_bp == service_level_bp]
        available = sorted({e.service_level_bp / 10_000 for e in every})
        shop_entries = (
            [
                e
                for e in repository.calibration_entries(
                    session, validation_run_id, forecast_run.model
                )
                if e.service_level_bp == service_level_bp
            ]
            if validation_run_id
            else []
        )
        monitoring = session.get(ModelRun, monitoring_run_id) if monitoring_run_id else None
        fits = {
            f.series_id: f
            for f in session.scalars(
                select(SeriesFit).where(SeriesFit.model_run_id == forecast_run.id)
            )
        }
        forecast = pd.DataFrame(
            session.execute(
                select(Forecast.series_id, Forecast.h, Forecast.day, Forecast.mean).where(
                    Forecast.model_run_id == forecast_run.id
                )
            ).all(),
            columns=["series_id", "h", "day", "mean"],
        )
        series = {
            sid: (store, item, unit)
            for sid, store, item, unit in session.execute(
                select(Series.id, Series.store_id, Series.product_id, Series.unit).where(
                    Series.dataset_id == forecast_run.dataset_id
                )
            )
        }
        dataset = session.get(Dataset, forecast_run.dataset_id)
        closed = closed_weekdays_of(session, forecast_run.dataset_id)
        aliases = catalog.item_aliases(session)
        terms = catalog.supply_terms(session)
        suppliers = catalog.suppliers_by_id(session)
        counts = catalog.latest_counts(session)
        previous = catalog.previous_counts(session)
        received = catalog.received_lines(session)
        rules = catalog.min_max_rules(session)
        orders_import, orders_as_of, outstanding = catalog.outstanding_orders(session)
        snapshots = repository.current_inventory(session, list(fits))
    if not entries:
        raise ValueError(
            f"the calibration run has no entries at service level {service_level_bp / 10_000:.2f}"
            f"; available: {', '.join(f'{a:.2f}' for a in available) or 'none'}"
        )
    if dataset is None or dataset.last_day is None:
        raise ValueError("the forecast run's dataset has no last day")
    last_day = dataset.last_day
    paths = forecast.pivot(index="series_id", columns="h", values="mean")
    first_forecast_day = pd.Timestamp(forecast["day"].min()).date()
    cells = _cells(entries)
    shop_cells = _cells(shop_entries)
    demoted = demoted_cells(monitoring)
    benchmark_status = {e.id: e.status for e in entries}
    skipped: dict[str, list[str]] = {name: [] for name in SUPPLY_REASONS}
    plans: list[dict[str, Any]] = []
    needs_sales: set[str] = set()
    for series_id, fit in fits.items():
        store, code, unit = series.get(series_id, ("", series_id, "piece"))
        item = aliases.get(code, code)
        m0_reason: str | None = None
        if unit != "piece":
            m0_reason = "unit_not_calibrated"
        elif int(fit.params.get("observed_days_after_launch", min_observed_days)) < (
            min_observed_days
        ):
            m0_reason = "insufficient_history"
        if m0_reason is not None and item not in rules:
            skipped[m0_reason].append(series_id)
            continue
        options = terms.get(item, [])
        if not options:
            skipped["no_supplier_terms"].append(series_id)
            continue
        preferred = [t for t in options if t["preferred"]]
        if preferred:
            term = preferred[0]
        elif len(options) == 1:
            term = options[0]
        else:
            skipped["no_preferred_supplier"].append(series_id)
            continue
        lead = term["lead_time_days"]
        if lead is None:
            skipped["no_lead_time"].append(series_id)
            continue
        review = planner.review_days(term["order_weekdays"])
        window = lead + review
        uncertainty: planner.Uncertainty | None = None
        mode = "M0"
        own_data = False
        demoted_note: str | None = None
        if m0_reason is None:
            shop = planner.pick_uncertainty(
                shop_cells.get(fit.segment) or shop_cells.get("all", []), window
            )
            if shop is not None and not shop.borrowed and shop.cell.status == "validated":
                uncertainty, own_data = shop, True
            else:
                uncertainty = planner.pick_uncertainty(
                    cells.get(fit.segment) or cells.get("all", []), window
                )
                own_data = not transferred
            if uncertainty is None:
                m0_reason = "lead_time_beyond_calibration"
                if item not in rules:
                    skipped[m0_reason].append(series_id)
                    continue
            else:
                mode = (
                    "M2"
                    if own_data
                    and not uncertainty.borrowed
                    and uncertainty.cell.status == "validated"
                    else "M1"
                )
                key = (uncertainty.cell.segment, uncertainty.cell.window, service_level_bp)
                if mode == "M2" and key in demoted:
                    mode = "M1"
                    demoted_note = (
                        f"taken out of M2 by monitoring run {monitoring_run_id}: coverage of "
                        "earlier lines was outside the tolerance"
                    )
        count = counts.get((store, item))
        snap = snapshots.get(series_id)
        # (on hand, counted on, stock count id, snapshot id, source)
        stock: tuple[float, date, int | None, int | None, str]
        real_snap = snap if snap is not None and snap.source != DEMO_SOURCE else None
        if count is not None and (real_snap is None or count.counted_on >= real_snap.as_of_day):
            stock = (count.on_hand, count.counted_on, count.id, None, "stock count")
        elif real_snap is not None:
            stock = (
                real_snap.on_hand,
                real_snap.as_of_day,
                None,
                real_snap.id,
                real_snap.source,
            )
        elif snap is not None:
            stock = (snap.on_hand, snap.as_of_day, None, snap.id, snap.source)
        else:
            skipped["no_stock_position"].append(series_id)
            continue
        before = previous.get((store, item)) if stock[2] is not None else None
        if stock[1] < last_day or before is not None:
            needs_sales.add(series_id)
        plans.append(
            {
                "series_id": series_id,
                "store": store,
                "code": code,
                "item": item,
                "fit": fit,
                "term": term,
                "lead": lead,
                "review": review,
                "window": window,
                "uncertainty": uncertainty,
                "mode": mode,
                "m0_reason": m0_reason,
                "demoted_note": demoted_note,
                "stock": stock,
                "previous": before,
                "snap": snap,
            }
        )
    sales_by_series: dict[str, pd.DataFrame] = {}
    if needs_sales:
        with factory() as session:
            panel = panel_from_db(session, forecast_run.dataset_id)
        panel = panel[panel["id"].isin(needs_sales)]
        sales_by_series = {str(k): g for k, g in panel.groupby("id")}

    def sold(series_id: str, after: date, through: date) -> float:
        rows = sales_by_series.get(series_id)
        if rows is None:
            return 0.0
        dates = rows["date"]
        keep = (dates > pd.Timestamp(after)) & (dates <= pd.Timestamp(through))
        return float(rows.loc[keep, "sales"].fillna(0).sum())

    rows: list[dict[str, Any]] = []
    lines: list[dict[str, Any]] = []
    status_counts: dict[str, int] = {}
    mode_counts: dict[str, int] = {}
    check_counts: dict[str, int] = {}
    n_borrowed = n_rolled = 0
    for plan in plans:
        series_id, term = plan["series_id"], plan["term"]
        uncertainty, mode = plan["uncertainty"], plan["mode"]
        counted, counted_on, count_id, snapshot_id, source = plan["stock"]
        position = planner.roll_forward(
            counted, counted_on, last_day, sold(series_id, counted_on, last_day), source
        )
        before = plan["previous"]
        received_since = (
            0.0
            if before is None
            else sum(
                qty
                for day, qty in received.get((plan["store"], plan["item"]), [])
                if before.counted_on < day <= counted_on
            )
        )
        stock_check = planner.check_stock(
            source != DEMO_SOURCE,
            counted_on,
            last_day,
            None if before is None else (before.on_hand, before.counted_on),
            counted if before is not None else None,
            0.0 if before is None else sold(series_id, before.counted_on, counted_on),
            received_since,
        )
        if orders_import is not None:
            on_order = outstanding.get((plan["store"], plan["item"]), 0.0)
            on_order_source = f"open orders as of {orders_as_of}"
        elif plan["snap"] is not None:
            on_order = float(plan["snap"].on_order)
            on_order_source = "stock import (on_order column)"
        else:
            on_order, on_order_source = 0.0, "none recorded"
        path = paths.loc[series_id].to_numpy(dtype=np.float64)
        f_lead = planner.window_demand(path, plan["lead"], first_forecast_day, closed)
        f_window = planner.window_demand(path, plan["window"], first_forecast_day, closed)
        ip = position.on_hand + on_order
        warnings: list[str] = []
        if mode == "M0":
            low, high = rules[plan["item"]]
            ss, calibrated_demand, level = 0.0, f_window, high
            raw = planner.min_max_need(ip, low, high)
            status = RULE_BASED
            warnings.append(
                f"{MODE_NOTES['M0']} ({_M0_NOTES[plan['m0_reason']]}): order up to "
                f"{high:g} once the position is at or below {low:g}"
            )
        else:
            ss, calibrated_demand = planner.safety_stock(
                uncertainty, path, first_forecast_day, closed
            )
            level = max(f_window + ss, 0.0)
            raw = level - ip
            status = (
                "transferred"
                if transferred and uncertainty.cell.entry_id in benchmark_status
                else uncertainty.cell.status
            )
            warnings.extend(WARNINGS[status])
            if uncertainty.borrowed:
                warnings.append(uncertainty.label)
                n_borrowed += 1
            if plan["demoted_note"]:
                warnings.append(plan["demoted_note"])
        steps = planner.apply_supply_terms(raw, term["moq"], term["pack_size"])
        order_quantity = 0.0 if stock_check.withholds else steps.order_quantity
        value = (
            None
            if term["unit_cost"] is None or stock_check.withholds
            else round(order_quantity * term["unit_cost"], 6)
        )
        note = position.note()
        if note:
            warnings.append(note)
            n_rolled += 1
        count_warning = stock_check.warning()
        if count_warning:
            warnings.append(count_warning)
        daily = float(path.mean())
        validated = mode == "M2"
        breakdown = {
            "planner": "supply",
            "mode": mode,
            "mode_note": MODE_NOTES[mode],
            "series_id": series_id,
            "model": forecast_run.model,
            "segment": plan["fit"].segment,
            "item_id": plan["item"],
            "sales_item_code": plan["code"],
            "supplier_id": term["supplier_id"],
            "supplier_sku": term["supplier_sku"],
            "supplier_choice": "preferred" if term["preferred"] else "only supplier",
            "lead_time_days": plan["lead"],
            "lead_time_source": term["lead_time_source"],
            "review_days": plan["review"],
            "order_weekdays": term["order_weekdays"],
            "protection_window_days": plan["window"],
            "closed_weekdays": [WEEKDAYS[d] for d in closed],
            "service_level": service_level_bp / 10_000,
            "expected_demand_lead_time": f_lead,
            "expected_demand_protection_window": f_window,
            "uncertainty": None if uncertainty is None else uncertainty.label,
            "uncertainty_window_days": None if uncertainty is None else uncertainty.cell.window,
            "uncertainty_kind": None if uncertainty is None else uncertainty.cell.kind,
            "uncertainty_borrowed": False if uncertainty is None else uncertainty.borrowed,
            "uncertainty_validated": validated,
            "uncertainty_source": (
                None
                if uncertainty is None
                else "this dataset's validation run"
                if uncertainty.cell.entry_id not in benchmark_status
                else "calibration run"
            ),
            "error_quantile": None if uncertainty is None else uncertainty.cell.error_quantile,
            "expected_demand_uncertainty_window": calibrated_demand,
            "safety_stock": ss,
            "safety_stock_method": (
                "none: the shop's min/max rule"
                if uncertainty is None
                else "empirical window errors (per segment), in units of the calibrated "
                f"{uncertainty.cell.window}-day window"
            ),
            "order_up_to_level": level,
            "min_stock": rules[plan["item"]][0] if mode == "M0" else None,
            "max_stock": rules[plan["item"]][1] if mode == "M0" else None,
            "stock_source": source,
            "stock_counted_on": str(counted_on),
            "on_hand_counted": counted,
            "sold_since_count": position.sold_since_count,
            "on_hand": position.on_hand,
            "on_order": on_order,
            "on_order_source": on_order_source,
            "inventory_position": ip,
            "stock_check": stock_check.status,
            "stock_check_detail": stock_check.detail,
            "received_since_previous_count": received_since,
            "quantity_steps": steps.to_dict(),
            "quantity_if_stock_is_right": steps.order_quantity,
            "moq": term["moq"],
            "pack_size": term["pack_size"],
            "order_quantity_raw": steps.raw,
            "order_quantity": order_quantity,
            "unit_cost": term["unit_cost"],
            "currency": term["currency"],
            "order_value": value,
            "calibration_status": status,
            "calibration_status_on_benchmark": (
                None if uncertainty is None else benchmark_status.get(uncertainty.cell.entry_id)
            ),
            "calibration_segment": None if uncertainty is None else uncertainty.cell.segment,
            "warnings": warnings,
            "assumptions": [
                *list(ASSUMPTIONS),
                "supplier lead time as recorded in the catalog",
                "order days as recorded",
            ],
        }
        status_counts[status] = status_counts.get(status, 0) + 1
        mode_counts[mode] = mode_counts.get(mode, 0) + 1
        check_counts[stock_check.status] = check_counts.get(stock_check.status, 0) + 1
        rows.append(
            {
                "model_run_id": run_id,
                "series_id": series_id,
                "lead_time_days": plan["lead"],
                "service_level_bp": service_level_bp,
                "inventory_snapshot_id": snapshot_id,
                "calibration_entry_id": None if uncertainty is None else uncertainty.cell.entry_id,
                "review_days": plan["review"],
                "case_pack": int(term["pack_size"]),
                "segment": plan["fit"].segment,
                "calibration_status": status,
                "expected_demand_lead_time": f_lead,
                "expected_demand_protection_window": f_window,
                "safety_stock": ss,
                "order_up_to_level": level,
                "inventory_position": ip,
                "order_quantity_raw": steps.raw,
                "order_quantity": order_quantity,
                "days_of_cover": position.on_hand / daily if daily > 0 else None,
                "breakdown": breakdown,
                "planner": "supply",
                "supplier_id": term["supplier_id"],
                "moq": term["moq"],
                "unit_cost": term["unit_cost"],
                "order_value": value,
                "stock_count_id": count_id,
                "open_orders_import_id": orders_import,
                "mode": mode,
                "stock_check": stock_check.status,
            }
        )
        lines.append(
            {
                "supplier_id": term["supplier_id"],
                "store_id": plan["store"],
                "order_quantity": order_quantity,
                "order_value": value,
            }
        )
    metrics: dict[str, Any] = {
        "n_recommendations": len(rows),
        "n_series": len(fits),
        "status_counts": status_counts,
        "mode_counts": mode_counts,
        "stock_check_counts": check_counts,
        "n_uncertainty_borrowed": n_borrowed,
        "n_counts_rolled_forward": n_rolled,
        "open_orders_snapshot": orders_import,
        "validation_run": validation_run_id,
        "monitoring_run": monitoring_run_id,
        "demoted_cells": [
            {"segment": s, "window_days": w, "service_level_bp": bp} for s, w, bp in sorted(demoted)
        ],
        "supplier_orders": [o.to_dict() for o in planner.supplier_orders(lines, suppliers)],
    }
    notes = {
        "unit_not_calibrated": "uncertainty is calibrated for unit counts only; items sold by "
        "weight or volume get forecasts but no recommendation unless they have min_stock and "
        "max_stock",
        "insufficient_history": "fewer observed days than the minimum; items with min_stock and "
        "max_stock get a rule-based (M0) line instead",
        "lead_time_beyond_calibration": "the protection window is longer than every calibrated "
        "window; items with min_stock and max_stock get a rule-based (M0) line instead",
    }
    for name, members in skipped.items():
        metrics[name] = {"count": len(members), "series": sorted(members)}
        if name in notes:
            metrics[name]["note"] = notes[name]
    return rows, metrics


_M0_NOTES = {
    "unit_not_calibrated": "sold by weight or volume",
    "insufficient_history": "too little sales history for a forecast-based quantity",
    "lead_time_beyond_calibration": "the protection window is beyond every calibrated window",
}


def _grid_plan(
    factory: sessionmaker[Session],
    run_id: str,
    forecast_run: ModelRun,
    calibration_run_id: str,
    transferred: bool,
    case_pack: int,
    min_observed_days: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The grid planner: one line per series and supported (lead time, service level)."""
    forecast_run_id = forecast_run.id
    with factory() as session:
        # anchors only, and no zero lead time: a format-2 export also has interpolated windows
        # and W = 7 (L = 0) for the supply planner, which the fixed grid does not need
        entries = [
            e
            for e in repository.calibration_entries(session, calibration_run_id, forecast_run.model)
            if e.kind == "anchor" and e.lead_time_days >= 1
        ]
        fits = {
            f.series_id: f
            for f in session.scalars(
                select(SeriesFit).where(SeriesFit.model_run_id == forecast_run_id)
            )
        }
        paths = pd.DataFrame(
            session.execute(
                select(Forecast.series_id, Forecast.h, Forecast.mean).where(
                    Forecast.model_run_id == forecast_run_id
                )
            ).all(),
            columns=["series_id", "h", "mean"],
        ).pivot(index="series_id", columns="h", values="mean")
        stock = repository.current_inventory(session, list(fits))
        units = dict(
            session.execute(
                select(Series.id, Series.unit).where(Series.dataset_id == forecast_run.dataset_id)
            ).all()
        )
    if not entries:
        raise ValueError("the calibration run has no entries for the served model")
    if not stock:
        raise ValueError("no series has a stock position; import stock counts first")
    by_segment: dict[str, list[CalibrationEntry]] = {}
    for entry in entries:
        by_segment.setdefault(entry.segment, []).append(entry)
    rows = []
    status_counts: dict[str, int] = {}
    insufficient: list[str] = []
    no_stock: list[str] = []
    not_calibrated: list[str] = []
    for series_id, fit in fits.items():
        if units.get(series_id, "piece") != "piece":
            not_calibrated.append(series_id)
            continue
        observed = int(fit.params.get("observed_days_after_launch", min_observed_days))
        if observed < min_observed_days:
            insufficient.append(series_id)
            continue
        if series_id not in stock:
            no_stock.append(series_id)
            continue
        usable = by_segment.get(fit.segment) or by_segment.get("all", [])
        path = paths.loc[series_id].to_numpy(dtype=np.float64)
        snap = stock[series_id]
        daily = float(path.mean())
        for entry in usable:
            status = "transferred" if transferred else entry.status
            rec = recommend(
                series_id=series_id,
                model=forecast_run.model,
                segment=fit.segment,
                daily_forecast=path,
                error_quantile=entry.error_quantile,
                validated=status == "validated",
                on_hand=snap.on_hand,
                on_order=snap.on_order,
                lead_time=entry.lead_time_days,
                review=entry.review_days,
                service_level=entry.service_level_bp / 10_000,
                case_pack=case_pack,
            ).to_dict()
            rec["warnings"] = list(WARNINGS[status])
            rec["calibration_status"] = status
            rec["calibration_status_on_benchmark"] = entry.status
            rec["calibration_segment"] = entry.segment
            rec["stock_source"] = snap.source
            status_counts[status] = status_counts.get(status, 0) + 1
            rows.append(
                {
                    "model_run_id": run_id,
                    "series_id": series_id,
                    "lead_time_days": entry.lead_time_days,
                    "service_level_bp": entry.service_level_bp,
                    "inventory_snapshot_id": snap.id,
                    "calibration_entry_id": entry.id,
                    "review_days": entry.review_days,
                    "case_pack": case_pack,
                    "segment": fit.segment,
                    "calibration_status": status,
                    "expected_demand_lead_time": rec["expected_demand_lead_time"],
                    "expected_demand_protection_window": rec["expected_demand_protection_window"],
                    "safety_stock": rec["safety_stock"],
                    "order_up_to_level": rec["order_up_to_level"],
                    "inventory_position": rec["inventory_position"],
                    "order_quantity_raw": rec["order_quantity_raw"],
                    "order_quantity": rec["order_quantity"],
                    "days_of_cover": snap.on_hand / daily if daily > 0 else None,
                    "breakdown": rec,
                }
            )
    metrics = {
        "n_recommendations": len(rows),
        "n_series": len(fits),
        "status_counts": status_counts,
        "insufficient_history": {"count": len(insufficient), "series": sorted(insufficient)},
        "no_stock_position": {"count": len(no_stock), "series": sorted(no_stock)},
        "unit_not_calibrated": {
            "count": len(not_calibrated),
            "series": sorted(not_calibrated),
            "note": "uncertainty is calibrated for unit counts only; items sold by weight "
            "or volume get forecasts but no recommendation",
        },
    }
    return rows, metrics


def run_recommendations(
    factory: sessionmaker[Session],
    forecast_run_id: str,
    calibration_run_id: str,
    case_pack: int = 1,
    min_observed_days: int = MIN_OBSERVED_DAYS,
    planner: Literal["grid", "supply"] = "grid",
    service_level: float = 0.95,
    validation_run_id: str | None = None,
    monitoring_run_id: str | None = None,
) -> str:
    """Compute order-up-to recommendations for every eligible series and supported setting.

    `planner="grid"` (the default) gives one line per series for every calibrated (lead time,
    service level), with the job's `case_pack`. `planner="supply"` gives one line per series at
    `service_level`, using the item's supplier terms, stock counts and open orders (see
    `inventory.planner`); series it cannot plan are listed with a reason.

    Series with fewer than `min_observed_days` observed days after launch ("insufficient
    observed history"), without a stock position, or sold by weight or volume (kg, l: the
    lead-time uncertainty is calibrated on unit counts only) get no recommendation and are
    listed in the run's metrics instead.

    Supply planner only: `validation_run_id` is this dataset's own validation run
    (`services.validation`), whose validated cells give mode M2; `monitoring_run_id` is a
    monitoring run (`services.monitoring`) whose demoted cells are kept out of M2.
    """
    started = _now()
    clock = time.perf_counter()
    run_id = str(uuid.uuid4())
    with factory() as session:
        forecast_run = session.get(ModelRun, forecast_run_id)
        calibration_run = session.get(ModelRun, calibration_run_id)
    if (
        forecast_run is None
        or forecast_run.status != "succeeded"
        or forecast_run.kind != "forecast"
    ):
        raise ValueError("a succeeded forecast run is required")
    if (
        calibration_run is None
        or calibration_run.status != "succeeded"
        or calibration_run.kind != "calibration"
    ):
        raise ValueError("a succeeded calibration run is required")
    transferred = calibration_run.dataset_id != forecast_run.dataset_id
    if planner not in ("grid", "supply"):
        raise ValueError("planner must be 'grid' or 'supply'")
    if planner == "grid" and (validation_run_id or monitoring_run_id):
        raise ValueError("validation and monitoring runs are used by the supply planner only")
    with factory() as session:
        for run_id_, kind in ((validation_run_id, "validation"), (monitoring_run_id, "monitoring")):
            if run_id_ is None:
                continue
            other = session.get(ModelRun, run_id_)
            if other is None or other.kind != kind or other.status != "succeeded":
                raise ValueError(f"a succeeded {kind} run is required")
            if other.dataset_id != forecast_run.dataset_id:
                raise ValueError(f"the {kind} run belongs to another dataset")
    config: dict[str, Any] = {
        "planner": planner,
        "review_days": REVIEW_DAYS if planner == "grid" else "from the supplier's order days",
        "case_pack": case_pack if planner == "grid" else "from the supplier's pack size",
        "policy": "order-up-to",
        "min_observed_days": min_observed_days,
        "calibration_transferred": transferred,
        "calibration_dataset": calibration_run.dataset_id,
    }
    if planner == "supply":
        config["validation_run_id"] = validation_run_id
        config["monitoring_run_id"] = monitoring_run_id
        config["stock_check"] = {
            "max_count_age_days": STOCK_MAX_AGE_DAYS,
            "stale": "warning 'stock unverified'; the quantity is kept",
            "mismatch": f"quantity withheld when the count differs by more than "
            f"{MISMATCH_UNITS:g} units and {MISMATCH_SHARE:.0%} from the previous count minus "
            "recorded sales plus received quantities (open-order lines dated by expected, else "
            "order, day)",
        }

    def failed(error: str) -> ModelRun:
        return ModelRun(
            id=str(uuid.uuid4()),
            kind="recommendation",
            status="failed",
            model=forecast_run.model,
            dataset_id=forecast_run.dataset_id,
            cutoff_day=forecast_run.cutoff_day,
            parent_forecast_run_id=forecast_run_id,
            parent_calibration_run_id=calibration_run_id,
            code_version=code_version(),
            config=config,
            metrics={},
            error=error,
            started_at=started,
            finished_at=_now(),
        )

    with _run_guard(factory, failed):
        if planner == "supply":
            rows, metrics = _supply_plan(
                factory,
                run_id,
                forecast_run,
                calibration_run_id,
                transferred,
                to_bp(service_level),
                min_observed_days,
                validation_run_id,
                monitoring_run_id,
            )
        else:
            rows, metrics = _grid_plan(
                factory,
                run_id,
                forecast_run,
                calibration_run_id,
                transferred,
                case_pack,
                min_observed_days,
            )
        metrics["runtime_seconds"] = round(time.perf_counter() - clock, 2)
        with transaction(factory) as session:
            session.add(
                ModelRun(
                    id=run_id,
                    kind="recommendation",
                    status="succeeded",
                    model=forecast_run.model,
                    dataset_id=forecast_run.dataset_id,
                    cutoff_day=forecast_run.cutoff_day,
                    parent_forecast_run_id=forecast_run_id,
                    parent_calibration_run_id=calibration_run_id,
                    code_version=code_version(),
                    config=config,
                    metrics=metrics,
                    started_at=started,
                    finished_at=_now(),
                )
            )
            session.flush()
            for start in range(0, len(rows), INSERT_CHUNK):
                session.execute(insert(Recommendation), rows[start : start + INSERT_CHUNK])
    return run_id


# --- CLI -------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """`inventra-batch all --panel … --calibration …` runs the whole pipeline."""
    parser = argparse.ArgumentParser(prog="inventra-batch", description="Batch serving pipeline.")
    parser.add_argument("--database-url", help="defaults to INVENTRA_DATABASE_URL / settings")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init-db", help="apply database migrations")
    everything = commands.add_parser(
        "all", help="migrate, load, calibrate, forecast, stock, recommend"
    )
    everything.add_argument("--panel", type=Path, required=True)
    everything.add_argument("--calibration", type=Path, required=True)
    args = parser.parse_args(argv)
    settings = Settings()
    url = args.database_url or settings.database_url
    if url.startswith("sqlite:///"):
        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    upgrade(url)
    if args.command == "init-db":
        print(f"database migrated: {url}")
        return 0
    manifest_path = args.panel.with_name(args.panel.name.replace(".parquet", ".manifest.json"))
    try:
        meta = json.loads(manifest_path.read_text())
        panel = pd.read_parquet(args.panel)
    except (FileNotFoundError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    config = PipelineConfig(**meta["config"])
    factory = session_factory(make_engine(url))
    timings: dict[str, float] = {}
    clock = time.perf_counter()
    dataset = load_dataset(
        factory, panel, meta["dataset_hash"], f"prepared panel {args.panel.name}"
    )
    timings["load_seconds"] = time.perf_counter() - clock
    clock = time.perf_counter()
    calibration_run = import_calibration(factory, args.calibration, dataset)
    timings["calibration_seconds"] = time.perf_counter() - clock
    clock = time.perf_counter()
    forecast_run = run_forecast(factory, dataset, config)
    timings["forecast_seconds"] = time.perf_counter() - clock
    clock = time.perf_counter()
    stocked = seed_demo_stock(factory, dataset)
    timings["demo_stock_seconds"] = time.perf_counter() - clock
    clock = time.perf_counter()
    rec_run = run_recommendations(
        factory, forecast_run, calibration_run, min_observed_days=settings.min_observed_days
    )
    timings["recommendation_seconds"] = time.perf_counter() - clock
    print(
        json.dumps(
            {
                "dataset": dataset,
                "calibration_run": calibration_run,
                "forecast_run": forecast_run,
                "demo_stock_rows": stocked,
                "recommendation_run": rec_run,
                "timings": {k: round(v, 2) for k, v in timings.items()},
                "peak_rss_mib": round(_peak_rss_mib(), 1),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
