"""Batch serving pipeline: load data, import calibration, forecast, seed demo stock, recommend.

Every run is written in **one transaction**: the `model_runs` row (already in its final
"succeeded" state) and every row that references it. A reader therefore sees either the whole
run or nothing. If anything fails, the transaction rolls back and a separate "failed" run is
recorded with the error, and no partial output is kept. Runs are immutable afterwards (an
ORM-level guard refuses updates and deletes).

Provenance on every run: dataset hash, code version (git commit, with "-dirty" when the
working tree has uncommitted changes, plus the package version), model name, configuration,
cutoff and parent runs.

Scope: the 500-series M5 sample (three stores), with recorded (stockout-censored) sales as
demand. Serving uses Kalman LL+S7, the default of `models.selection`. LightGBM and the other
offline models are not served.
"""

import argparse
import json
import resource
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import insert, select
from sqlalchemy.orm import Session, sessionmaker

import inventra
from inventra.config import PipelineConfig, Settings
from inventra.db import repository
from inventra.db.migrate import upgrade
from inventra.db.models import (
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
    Store,
)
from inventra.db.session import make_engine, session_factory, transaction
from inventra.evaluation.masks import FoldMasks, history_frame, training_flags
from inventra.evaluation.segments import segments_at_cutoff
from inventra.evaluation.splits import Fold
from inventra.inventory.policy import recommend
from inventra.models.kalman import forecast_moments, make_kalman
from inventra.models.selection import ModelSelection

HORIZON = 28
REVIEW_DAYS = 7
DEMO_STOCK_DAYS = 7
DEMO_STOCK_WINDOW = 28
SCOPE_NOTE = (
    "M5 Forecasting - Accuracy sample: 500 series from stores CA_1, TX_1 and WI_1, equal "
    "allocation per store x category x pattern stratum (not population-weighted); recorded "
    "sales are stockout-censored demand."
)
INSERT_CHUNK = 50_000


def code_version() -> str:
    """Git commit (with -dirty if the tree has changes) plus the package version."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return f"{sha}{'-dirty' if dirty else ''}+inventra-{inventra.__version__}"
    except (OSError, subprocess.CalledProcessError):
        return f"unknown+inventra-{inventra.__version__}"


def _now() -> datetime:
    return datetime.now(UTC)


def _peak_rss_mib() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(peak / 2**20 if sys.platform == "darwin" else peak / 2**10)


@contextmanager
def _run_guard(
    factory: sessionmaker[Session], failed_run: Callable[[str], ModelRun]
) -> Iterator[None]:
    """On any error, record a failed run (in its own transaction) and re-raise."""
    try:
        yield
    except Exception as exc:
        with transaction(factory) as session:
            session.add(failed_run(f"{type(exc).__name__}: {exc}"))
        raise


# --- reference data ------------------------------------------------------------------------


def load_dataset(
    factory: sessionmaker[Session], panel: pd.DataFrame, dataset_hash: str, source: str
) -> str:
    """Load stores, products, series and daily sales for a validated panel (idempotent)."""
    with transaction(factory) as session:
        if session.get(Dataset, dataset_hash) is not None:
            return dataset_hash
        ids = panel.groupby("id", observed=True).first()
        session.add(
            Dataset(
                id=dataset_hash,
                source=source,
                n_series=len(ids),
                first_day=pd.Timestamp(panel["date"].min()).date(),
                last_day=pd.Timestamp(panel["date"].max()).date(),
                scope_note=SCOPE_NOTE,
                loaded_at=_now(),
            )
        )
        stores = ids[["store_id", "state_id"]].astype(str).drop_duplicates("store_id")
        session.execute(
            insert(Store), [{"id": s, "state": t} for s, t in stores.itertuples(index=False)]
        )
        products = ids[["item_id", "dept_id", "cat_id"]].astype(str).drop_duplicates("item_id")
        session.execute(
            insert(Product),
            [{"id": i, "dept_id": d, "cat_id": c} for i, d, c in products.itertuples(index=False)],
        )
        session.execute(
            insert(Series),
            [
                {
                    "id": str(sid),
                    "product_id": str(r.item_id),
                    "store_id": str(r.store_id),
                    "dataset_id": dataset_hash,
                }
                for sid, r in ids.iterrows()
            ],
        )
        frame = pd.DataFrame(
            {
                "series_id": panel["id"].astype(str).to_numpy(),
                "day": pd.to_datetime(panel["date"]).dt.date.to_numpy(),
                "d_num": panel["d_num"].astype(int).to_numpy(),
                "units": panel["sales"].astype(int).to_numpy(),
                "sell_price": panel["sell_price"].astype(float).to_numpy(),
                "snap": panel["snap"].astype(int).to_numpy(),
                "event_name": panel["event_name_1"].astype(object).to_numpy(),
            }
        )
        frame["sell_price"] = (
            frame["sell_price"].astype(object).where(frame["sell_price"].notna(), None)
        )
        frame["event_name"] = frame["event_name"].where(frame["event_name"].notna(), None)
        records = [{str(k): v for k, v in r.items()} for r in frame.to_dict("records")]
        for start in range(0, len(records), INSERT_CHUNK):
            session.execute(insert(DailySales), records[start : start + INSERT_CHUNK])
    return dataset_hash


def panel_from_db(session: Session, dataset_id: str, cutoff: date | None = None) -> pd.DataFrame:
    """Rebuild a panel-shaped frame (days up to `cutoff`) from the database."""
    query = (
        select(
            DailySales.series_id,
            DailySales.day,
            DailySales.d_num,
            DailySales.units,
            DailySales.sell_price,
            DailySales.snap,
            Series.store_id,
            Store.state,
            Product.dept_id,
            Product.cat_id,
            Product.id,
        )
        .join(Series, Series.id == DailySales.series_id)
        .join(Store, Store.id == Series.store_id)
        .join(Product, Product.id == Series.product_id)
        .where(Series.dataset_id == dataset_id)
    )
    if cutoff is not None:
        query = query.where(DailySales.day <= cutoff)
    rows = session.execute(query).all()
    frame = pd.DataFrame(
        rows,
        columns=[
            "id",
            "date",
            "d_num",
            "sales",
            "sell_price",
            "snap",
            "store_id",
            "state_id",
            "dept_id",
            "cat_id",
            "item_id",
        ],
    )
    frame["date"] = pd.to_datetime(frame["date"]).astype("datetime64[ns]")
    frame["sales"] = frame["sales"].astype(np.int16)
    frame["sell_price"] = frame["sell_price"].astype("float32")
    return frame.sort_values(["id", "d_num"], kind="stable").reset_index(drop=True)


# --- calibration -----------------------------------------------------------------------------


def import_calibration(factory: sessionmaker[Session], path: Path, dataset_id: str) -> str:
    """Import a calibration export as an immutable calibration run."""
    started = _now()
    payload = json.loads(path.read_text())
    run_id = str(uuid.uuid4())
    models = sorted({entry["model"] for entry in payload["entries"]})
    config = {
        "source_file": path.name,
        "source": payload.get("source"),
        "rule": payload.get("rule"),
    }

    def failed(error: str) -> ModelRun:
        return ModelRun(
            id=str(uuid.uuid4()),
            kind="calibration",
            status="failed",
            model=",".join(models),
            dataset_id=dataset_id,
            code_version=code_version(),
            config=config,
            metrics={},
            error=error,
            started_at=started,
            finished_at=_now(),
        )

    with _run_guard(factory, failed):
        if payload.get("dataset_hash") != dataset_id:
            raise ValueError("calibration export was produced for a different dataset")
        with transaction(factory) as session:
            session.add(
                ModelRun(
                    id=run_id,
                    kind="calibration",
                    status="succeeded",
                    model=",".join(models),
                    dataset_id=dataset_id,
                    code_version=code_version(),
                    config=config,
                    metrics={
                        "n_entries": len(payload["entries"]),
                        "status_counts": pd.Series([e["status"] for e in payload["entries"]])
                        .value_counts()
                        .to_dict(),
                        "scope": payload.get("scope"),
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
                        "model": e["model"],
                        "segment": e["segment"],
                        "lead_time_days": int(e["lead_time_days"]),
                        "review_days": int(e["review_days"]),
                        "service_level": float(e["service_level"]),
                        "error_quantile": float(e["error_quantile"]),
                        "status": e["status"],
                        "overall_coverage": e.get("overall_coverage"),
                        "segment_coverage": e.get("segment_coverage"),
                        "n_calibration_windows": int(e["n_calibration_windows"]),
                    }
                    for e in payload["entries"]
                ],
            )
    return run_id


# --- forecasting -----------------------------------------------------------------------------


def run_forecast(
    factory: sessionmaker[Session],
    dataset_id: str,
    config: PipelineConfig,
    cutoff: date | None = None,
    selection: ModelSelection | None = None,
) -> str:
    """Fit the served model on all history up to `cutoff` and store 28-day forecasts."""
    selection = selection or ModelSelection()
    if selection.models_in_use() != ["kalman_ll_s7"]:
        raise NotImplementedError("batch serving currently supports only the Kalman LL+S7 default")
    started = _now()
    clock = time.perf_counter()
    run_id = str(uuid.uuid4())
    run_config: dict[str, Any] = {
        "selection": selection.model_dump(),
        "variant": "ll_s7",
        "intervals": "none stored (daily bands are not served as safety stock)",
        "stockout_mask": {
            "min_run": config.stockout_min_run,
            "prob_threshold": config.stockout_prob_threshold,
            "window_days": config.rate_window_days,
        },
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
        last_day = pd.Timestamp(panel["date"].max()).date()
        cutoff_num = int(panel["d_num"].max())
        fold = Fold("serve", "test", cutoff_num)
        flags = training_flags(panel, fold, config)
        masks = FoldMasks(
            train_unavailable=flags["is_unavailable"].to_numpy(dtype=bool),
            train_probable_stockout=flags["is_probable_stockout"].to_numpy(dtype=bool),
            test_unavailable=np.zeros(0, dtype=bool),
        )
        history = history_frame(panel, masks)
        model = make_kalman("ll_s7", "empirical").fit_for(history, run_id)
        means, _ = forecast_moments(model, HORIZON)
        point = np.clip(means, 0.0, None)
        segments = segments_at_cutoff(panel, cutoff_num).set_index("id")
        days = [last_day + timedelta(days=h) for h in range(1, HORIZON + 1)]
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
            "segment_counts": segments["segment"].astype(str).value_counts().to_dict(),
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


# --- demo stock ------------------------------------------------------------------------------


def seed_demo_stock(factory: sessionmaker[Session], dataset_id: str) -> int:
    """Deterministic, clearly labelled demo stock (not a real count). Idempotent per day."""
    with factory() as session:
        panel = panel_from_db(session, dataset_id)
        last_day = pd.Timestamp(panel["date"].max()).date()
        existing = session.scalars(
            select(InventorySnapshot.id).where(
                InventorySnapshot.source == "demo-simulated",
                InventorySnapshot.as_of_day == last_day,
            )
        ).first()
    if existing is not None:
        return 0
    recent = panel[panel["date"] > panel["date"].max() - pd.Timedelta(days=DEMO_STOCK_WINDOW)]
    mean = recent.groupby("id")["sales"].mean()
    note = (
        f"Deterministic demo stock, not a real count: {DEMO_STOCK_DAYS} days of mean daily "
        f"recorded sales over the {DEMO_STOCK_WINDOW} days to {last_day.isoformat()}, rounded; "
        "nothing on order."
    )
    rows = [
        {
            "series_id": str(series_id),
            "on_hand": float(np.round(value * DEMO_STOCK_DAYS)),
            "on_order": 0.0,
            "source": "demo-simulated",
            "as_of_day": last_day,
            "note": note,
            "created_at": _now(),
        }
        for series_id, value in mean.items()
    ]
    with transaction(factory) as session:
        session.execute(insert(InventorySnapshot), rows)
    return len(rows)


# --- recommendations -------------------------------------------------------------------------

WARNINGS = {
    "validated": (),
    "not_validated": ("uncertainty not validated for this segment and service level",),
    "not_checked": ("uncertainty not checked at this service level (outside the validated set)",),
}


def run_recommendations(
    factory: sessionmaker[Session],
    forecast_run_id: str,
    calibration_run_id: str,
    case_pack: int = 1,
) -> str:
    """Compute order-up-to recommendations for every series and supported setting."""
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
    config = {"review_days": REVIEW_DAYS, "case_pack": case_pack, "policy": "order-up-to"}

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
        with factory() as session:
            entries = repository.calibration_entries(
                session, calibration_run_id, forecast_run.model
            )
            fits = {
                f.series_id: f.segment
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
        if not entries:
            raise ValueError("the calibration run has no entries for the served model")
        missing = sorted(set(fits) - set(stock))
        if missing:
            raise ValueError(f"{len(missing)} series have no stock position, e.g. {missing[0]}")
        by_segment: dict[str, list[CalibrationEntry]] = {}
        for entry in entries:
            by_segment.setdefault(entry.segment, []).append(entry)
        rows = []
        status_counts: dict[str, int] = {}
        for series_id, segment in fits.items():
            usable = by_segment.get(segment) or by_segment.get("all", [])
            path = paths.loc[series_id].to_numpy(dtype=np.float64)
            snap = stock[series_id]
            daily = float(path.mean())
            for entry in usable:
                rec = recommend(
                    series_id=series_id,
                    model=forecast_run.model,
                    segment=segment,
                    daily_forecast=path,
                    error_quantile=entry.error_quantile,
                    validated=entry.status == "validated",
                    on_hand=snap.on_hand,
                    on_order=snap.on_order,
                    lead_time=entry.lead_time_days,
                    review=entry.review_days,
                    service_level=entry.service_level,
                    case_pack=case_pack,
                ).to_dict()
                rec["warnings"] = list(WARNINGS[entry.status])
                rec["calibration_status"] = entry.status
                rec["calibration_segment"] = entry.segment
                rec["stock_source"] = snap.source
                status_counts[entry.status] = status_counts.get(entry.status, 0) + 1
                rows.append(
                    {
                        "model_run_id": run_id,
                        "series_id": series_id,
                        "lead_time_days": entry.lead_time_days,
                        "service_level": entry.service_level,
                        "inventory_snapshot_id": snap.id,
                        "calibration_entry_id": entry.id,
                        "review_days": entry.review_days,
                        "case_pack": case_pack,
                        "segment": segment,
                        "calibration_status": entry.status,
                        "expected_demand_lead_time": rec["expected_demand_lead_time"],
                        "expected_demand_protection_window": rec[
                            "expected_demand_protection_window"
                        ],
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
            "runtime_seconds": round(time.perf_counter() - clock, 2),
        }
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
    url = args.database_url or Settings().database_url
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
    rec_run = run_recommendations(factory, forecast_run, calibration_run)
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
