"""Validation of lead-time uncertainty on a dataset's own history: what earns mode M2.

The benchmark calibration is "transferred" to every other dataset: it was never checked on that
shop's sales. This job checks the served model on the shop's own history, with the same
procedure as the M5 window study (`inventory.windows.window_calibration`):

1. **Rolling weekly origins.** Origins every 7 days, ending 7 days before the last sales day,
   at most the latest 52. At each origin the served model (`batch.fit_served_model`: masks,
   closing weekdays at 0) is fitted on the history up to that day only and forecasts 28 days
   ahead, extended past day 28 by repeating its last week. Series with fewer than
   `min_observed_days` observed days at an origin are left out there, as serving leaves them
   out (mode M0).
2. **Halves.** The earlier half of the origins calibrates the anchors; only windows ending on
   or before the first origin of the later half are used. The later half is scored.
3. **Windows.** For each origin c and window W, F is the forecast summed over days
   c+1 .. c+W and A the recorded sales (closing weekdays count as 0; windows with a missing
   day are left out). Anchors W = 7, 9, 14, 21, 28, 35, held-out W = 10, 17, 24.
4. **Gates,** per (segment, W) cell and service level, on top of coverage within ±0.05 overall
   and in the segment: at least 8 origins in each half, at least 200 scored windows, and a
   window MAE of the forecast below both naive references (the last observed day repeated,
   and the last observed week repeated). An entry is "validated" only when every gate passes
   (and, for an interpolated window, both neighbouring anchors and every held-out window).

The run is stored as a "validation" run of the dataset with its own calibration entries, and
the supply planner uses its validated cells for mode M2. A run whose gates fail is still
stored: its metrics say which gate failed for which cell, and nothing is tuned to pass.
"""

import time
import uuid
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sqlalchemy import insert
from sqlalchemy.orm import Session, sessionmaker

from inventra.config import PipelineConfig
from inventra.db.models import CALIBRATION_STATUSES, CalibrationEntry, Dataset, ModelRun
from inventra.db.session import transaction
from inventra.evaluation.masks import training_flags
from inventra.evaluation.splits import Fold
from inventra.inventory import leadtime as lt
from inventra.inventory import windows
from inventra.inventory.study import ALPHAS, CHECK_ALPHAS
from inventra.services import batch

MODEL = "kalman_ll_s7"
STEP_DAYS = 7
MAX_ORIGINS = 52
MIN_ORIGINS = 8
MIN_WINDOWS = 200
TOLERANCE = 0.05
RULE = windows.Rule(TOLERANCE, TOLERANCE, CHECK_ALPHAS, MIN_WINDOWS, MIN_ORIGINS)


def origins(first_num: int, last_num: int, min_history: int) -> list[int]:
    """Weekly origins ending 7 days before the last day, each with `min_history` days before
    it, at most the latest `MAX_ORIGINS`."""
    latest = last_num - min(windows.ANCHORS)
    out = list(range(latest, first_num + min_history - 2, -STEP_DAYS))
    return sorted(out)[-MAX_ORIGINS:]


def _naive_paths(
    sales: pd.DataFrame, ids: NDArray[np.str_], origin: int, closed_h: NDArray[np.bool_]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """28-day naive and seasonal-naive paths from recorded sales up to `origin`."""
    days = [d for d in sales.columns if int(str(d)) <= origin]
    history = sales.loc[list(ids), days]
    values = history.to_numpy(dtype=np.float64)
    last = np.zeros(len(ids))
    for i, row in enumerate(values):
        seen = row[~np.isnan(row)]
        last[i] = seen[-1] if len(seen) else 0.0
    naive = np.repeat(last[:, None], lt.HORIZON, axis=1)
    week = np.nan_to_num(values[:, -7:], nan=0.0)
    seasonal = np.tile(week, lt.HORIZON // 7)
    naive[:, closed_h] = 0.0
    seasonal[:, closed_h] = 0.0
    return naive, seasonal


def _mae_reasons(test: pd.DataFrame) -> tuple[dict[tuple[str, str, int], list[str]], list[Any]]:
    """Per (model, segment, W): a reason when the forecast's window MAE does not beat both
    references; and the MAE table for the run's metrics."""
    reasons: dict[tuple[str, str, int], list[str]] = {}
    table: list[Any] = []
    if test.empty:
        return reasons, table
    for window, group in test.groupby("window"):
        for segment in (lt.ALL_SEGMENTS, *sorted(group["segment"].unique())):
            part = group if segment == lt.ALL_SEGMENTS else group[group["segment"] == segment]
            mae = {
                name: float((part["actual"] - part[column]).abs().mean())
                for name, column in (
                    ("forecast", "forecast"),
                    ("naive", "naive"),
                    ("seasonal_naive", "seasonal_naive"),
                )
            }
            key = (MODEL, str(segment), int(str(window)))
            for name in ("naive", "seasonal_naive"):
                if not mae["forecast"] < mae[name]:
                    reasons.setdefault(key, []).append(
                        f"window MAE {mae['forecast']:.3f} not below {name} {mae[name]:.3f}"
                    )
            table.append({"window_days": key[2], "segment": key[1], **mae, "n": len(part)})
    return reasons, table


def run_validation(
    factory: sessionmaker[Session],
    dataset_id: str,
    config: PipelineConfig,
    min_observed_days: int = batch.MIN_OBSERVED_DAYS,
) -> str:
    """Validate the served model's window uncertainty on the dataset's own history."""
    started = batch._now()
    clock = time.perf_counter()
    run_id = str(uuid.uuid4())
    run_config: dict[str, Any] = {
        "model": MODEL,
        "anchors": list(windows.ANCHORS),
        "held_out": list(windows.HELD_OUT),
        "origin_step_days": STEP_DAYS,
        "max_origins": MAX_ORIGINS,
        "min_observed_days": min_observed_days,
        "gates": {
            "coverage_tolerance": TOLERANCE,
            "min_origins_per_half": MIN_ORIGINS,
            "min_windows_per_cell": MIN_WINDOWS,
            "beats": ["naive (last observed day)", "seasonal naive (last observed week)"],
            "checked_service_levels": list(CHECK_ALPHAS),
        },
        "demand": "recorded sales (understates demand during stockouts); closing weekdays 0",
        "libraries": batch.library_versions(),
    }

    def failed(error: str) -> ModelRun:
        return ModelRun(
            id=str(uuid.uuid4()),
            kind="validation",
            status="failed",
            model=MODEL,
            dataset_id=dataset_id,
            code_version=batch.code_version(),
            config=run_config,
            metrics={},
            error=error,
            started_at=started,
            finished_at=batch._now(),
        )

    with factory() as session:
        dataset = session.get(Dataset, dataset_id)
    if dataset is None or dataset.n_series == 0:
        raise ValueError("no loaded dataset with that id")
    with batch._run_guard(factory, failed):
        with factory() as session:
            panel = batch.panel_from_db(session, dataset_id)
            closed = batch.closed_weekdays_of(session, dataset_id)
        if panel.empty:
            raise ValueError("the dataset has no sales")
        first_num, last_num = int(panel["d_num"].min()), int(panel["d_num"].max())
        chosen = origins(first_num, last_num, min_observed_days)
        if len(chosen) < 2:
            raise ValueError(
                f"not enough history for validation: {last_num - first_num + 1} days, and each "
                f"origin needs {min_observed_days} days before it and 7 after"
            )
        half = len(chosen) // 2
        tune_origins, test_origins = chosen[:half], chosen[half:]
        first_test = test_origins[0]
        table = panel.assign(sales=np.where(panel["day_status"] == "closed", 0.0, panel["sales"]))
        sales = table.pivot_table(
            index=table["id"].astype(str),
            columns="d_num",
            values="sales",
            aggfunc="first",
            dropna=False,
        ).sort_index()
        flags = training_flags(panel, Fold("all", "test", last_num), config)
        stockout = (
            panel.assign(flag=flags["is_probable_stockout"].to_numpy(dtype=bool))
            .pivot_table(index=panel["id"].astype(str), columns="d_num", values="flag")
            .astype(bool)
            .sort_index()
        )
        parts: dict[str, list[pd.DataFrame]] = {"tune": [], "test": []}
        for origin in chosen:
            kind = "tune" if origin < first_test else "test"
            sub = panel[panel["d_num"] <= origin]
            fit = batch.fit_served_model(sub, config, closed, f"origin_{origin}")
            ids = np.asarray(fit.model.ids).astype(str)
            keep = np.array(
                [int(fit.observed_days.get(i, 0)) >= min_observed_days for i in ids], dtype=bool
            )
            if not keep.any():
                continue
            ids = ids[keep]
            segments = fit.segments.loc[list(ids), "segment"].astype(str).to_numpy(dtype=str)
            naive, seasonal = _naive_paths(sales, ids, origin, fit.closed_h)
            limit = first_test if kind == "tune" else last_num
            frames = {}
            for name, point in (
                ("forecast", fit.point[keep]),
                ("naive", naive),
                ("seasonal_naive", seasonal),
            ):
                paths = [lt.FoldPaths(f"o{origin}", kind, origin, ids, point, {}, segments)]
                frames[name] = pd.concat(
                    [
                        lt.window_table(paths, sales, stockout, (0,), w, limit, MODEL)
                        for w in sorted({*windows.ANCHORS, *windows.HELD_OUT})
                    ],
                    ignore_index=True,
                )
            frame = frames["forecast"]
            if frame.empty:
                continue
            frame["naive"] = frames["naive"]["forecast"].to_numpy()
            frame["seasonal_naive"] = frames["seasonal_naive"]["forecast"].to_numpy()
            parts[kind].append(frame[frame["actual"].notna()])
        tune = pd.concat(parts["tune"], ignore_index=True) if parts["tune"] else pd.DataFrame()
        test = pd.concat(parts["test"], ignore_index=True) if parts["test"] else pd.DataFrame()
        if tune.empty or test.empty:
            raise ValueError("no series had enough observed history at the validation origins")
        reasons, mae = _mae_reasons(test)
        result = windows.window_calibration(
            tune, test, ALPHAS, RULE, first_test, extra_reasons=reasons
        )
        entries = result.entries
        cells = [
            {
                "window_days": int(r["window"]),
                "kind": r["kind"],
                "segment": r["segment"],
                "service_level": float(r["alpha"]),
                "coverage": None if np.isnan(r["coverage"]) else float(r["coverage"]),
                "overall_coverage": (
                    None if np.isnan(r["overall_coverage"]) else float(r["overall_coverage"])
                ),
                "n_windows": int(r["n_windows"]),
                "passed": bool(r["passed"]),
                "reasons": list(r["reasons"]),
            }
            for r in result.checks.to_dict("records")
            if any(np.isclose(float(r["alpha"]), a) for a in CHECK_ALPHAS)
        ]
        statuses = entries["status"] if len(entries) else pd.Series(dtype=str)
        metrics = {
            "n_origins": {"calibration": len(tune_origins), "validation": len(test_origins)},
            "origin_days": {
                "first": str(_day(panel, chosen[0])),
                "first_validation": str(_day(panel, first_test)),
                "last": str(_day(panel, chosen[-1])),
            },
            "n_windows": {"calibration": len(tune), "validation": len(test)},
            "n_series_scored": int(test["id"].nunique()),
            "n_entries": len(entries),
            "status_counts": {s: int((statuses == s).sum()) for s in CALIBRATION_STATUSES},
            "n_validated_cells": int(sum(c["passed"] for c in cells)),
            "checks": cells,
            "window_mae": mae,
            "runtime_seconds": round(time.perf_counter() - clock, 2),
        }
        rows = [
            {
                "model_run_id": run_id,
                "model": MODEL,
                "segment": str(e["segment"]),
                "lead_time_days": int(e["lead_time_days"]),
                "review_days": int(e["review_days"]),
                "service_level_bp": batch.to_bp(float(e["service_level"])),
                "error_quantile": float(e["error_quantile"]),
                "status": str(e["status"]),
                "overall_coverage": _number(e["overall_coverage"]),
                "segment_coverage": _number(e["segment_coverage"]),
                "n_calibration_windows": int(e["n_calibration_windows"]),
                "window_days": int(e["window_days"]),
                "kind": str(e["kind"]),
                "n_origins": int(e["n_origins"]),
            }
            for e in entries.to_dict("records")
            if int(e["lead_time_days"]) >= 0
        ]
        with transaction(factory) as session:
            session.add(
                ModelRun(
                    id=run_id,
                    kind="validation",
                    status="succeeded",
                    model=MODEL,
                    dataset_id=dataset_id,
                    cutoff_day=dataset.last_day,
                    horizon_days=lt.HORIZON,
                    code_version=batch.code_version(),
                    config=run_config,
                    metrics=metrics,
                    started_at=started,
                    finished_at=batch._now(),
                )
            )
            session.flush()
            if rows:
                session.execute(insert(CalibrationEntry), rows)
    return run_id


def _number(value: Any) -> float | None:
    return None if value is None or (isinstance(value, float) and np.isnan(value)) else float(value)


def _day(panel: pd.DataFrame, d_num: int) -> date:
    return pd.Timestamp(panel.loc[panel["d_num"] == d_num, "date"].iloc[0]).date()
