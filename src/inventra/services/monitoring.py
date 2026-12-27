"""Monitoring: score stored supply-planner lines against the sales that came in afterwards.

A line made on day c with protection window W covers days c+1 .. c+W. Once a newer sales import
(the monitored dataset) contains all of those days, the line is scored:

- **covered:** recorded sales over the window A <= the line's order-up-to level S = F_W + SS;
- **error:** A - F_W (bias of the expected demand).

Lines are matched to the monitored dataset by (store, item). Lines whose window is not over yet,
or has a missing day, are counted but not scored. Lines from several runs overlap in time, so
they are not independent; the counts are reported as they are.

Per uncertainty cell (segment, window of the uncertainty, service level) and mode: the number of
scored lines, coverage and mean error. A cell that was in mode M2 is **demoted** when at least
30 of its lines were scored and its coverage is more than 0.05 from the service level. The
next supply run on the monitored dataset, given this monitoring run, puts that cell's lines in
M1. Nothing is promoted by monitoring: M2 comes only from a validation run.
"""

import time
import uuid
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from inventra.db.models import Dataset, ModelRun, Recommendation, Series
from inventra.db.session import transaction
from inventra.services import batch

MIN_SCORED = 30
TOLERANCE = 0.05


def _supply_runs(session: Session, before: date) -> list[ModelRun]:
    runs = session.scalars(
        select(ModelRun).where(
            ModelRun.kind == "recommendation",
            ModelRun.status == "succeeded",
            ModelRun.cutoff_day < before,
        )
    )
    return [r for r in runs if r.config.get("planner") == "supply"]


def run_monitoring(
    factory: sessionmaker[Session],
    dataset_id: str,
    recommendation_run_ids: list[str] | None = None,
) -> str:
    """Score earlier supply-planner lines on `dataset_id` (by default every supply run made
    before its last sales day) and record which M2 cells fall outside the tolerance."""
    started = batch._now()
    clock = time.perf_counter()
    run_id = str(uuid.uuid4())
    run_config: dict[str, Any] = {
        "recommendation_run_ids": recommendation_run_ids,
        "covered": "recorded sales over the protection window <= order-up-to level",
        "demote_when": f"M2 cell with >= {MIN_SCORED} scored lines and |coverage - service "
        f"level| > {TOLERANCE}",
        "matching": "by (store, item) between the line's dataset and this dataset",
    }

    def failed(error: str) -> ModelRun:
        return ModelRun(
            id=str(uuid.uuid4()),
            kind="monitoring",
            status="failed",
            model="kalman_ll_s7",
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
    if dataset is None or dataset.n_series == 0 or dataset.last_day is None:
        raise ValueError("no loaded dataset with that id")
    with batch._run_guard(factory, failed):
        with factory() as session:
            if recommendation_run_ids is None:
                runs = _supply_runs(session, dataset.last_day)
            else:
                runs = [r for r in (session.get(ModelRun, i) for i in recommendation_run_ids) if r]
                if len(runs) != len(recommendation_run_ids) or any(
                    r.kind != "recommendation"
                    or r.status != "succeeded"
                    or r.config.get("planner") != "supply"
                    for r in runs
                ):
                    raise ValueError("every run must be a succeeded supply-planner run")
            keys = {
                sid: (store, item)
                for sid, store, item in session.execute(
                    select(Series.id, Series.store_id, Series.product_id)
                )
            }
            lines = [
                (run, line)
                for run in runs
                for line in session.scalars(
                    select(Recommendation).where(Recommendation.model_run_id == run.id)
                )
            ]
            panel = batch.panel_from_db(session, dataset_id)
        run_config["recommendation_run_ids"] = [r.id for r in runs]
        closed = {"closed"}
        panel = panel.assign(
            sales=np.where(panel["day_status"].isin(closed), 0.0, panel["sales"]),
            store=panel["store_id"].astype(str),
            item=panel["item_id"].astype(str),
        )
        by_key = {k: g.set_index("date")["sales"] for k, g in panel.groupby(["store", "item"])}
        scored: list[dict[str, Any]] = []
        counts = {"scored": 0, "not_due": 0, "incomplete": 0, "unmatched": 0, "no_level": 0}
        for run, line in lines:
            if run.cutoff_day is None:
                continue
            b = line.breakdown
            window = int(b.get("protection_window_days") or 0)
            if line.mode == "M0" or window <= 0:
                counts["no_level"] += 1
                continue
            first = run.cutoff_day + timedelta(days=1)
            last = run.cutoff_day + timedelta(days=window)
            if last > dataset.last_day:
                counts["not_due"] += 1
                continue
            sales = by_key.get(keys.get(line.series_id, ("", "")))
            if sales is None:
                counts["unmatched"] += 1
                continue
            days = sales.loc[pd.Timestamp(first) : pd.Timestamp(last)]
            if len(days) != window or days.isna().any():
                counts["incomplete"] += 1
                continue
            actual = float(days.sum())
            counts["scored"] += 1
            scored.append(
                {
                    "recommendation_run": run.id,
                    "series_id": line.series_id,
                    "mode": line.mode,
                    "segment": b.get("calibration_segment") or line.segment,
                    "window_days": int(b.get("uncertainty_window_days") or window),
                    "service_level_bp": line.service_level_bp,
                    "actual": actual,
                    "expected": float(line.expected_demand_protection_window),
                    "level": float(line.order_up_to_level),
                    "covered": actual <= line.order_up_to_level,
                }
            )
        cells = []
        demoted = []
        frame = pd.DataFrame(scored)
        if not frame.empty:
            for key, group in frame.groupby(["segment", "window_days", "service_level_bp", "mode"]):
                segment, cell_window, bp, mode = (str(part) for part in key)
                alpha = int(bp) / 10_000
                coverage = float(group["covered"].mean())
                cell = {
                    "segment": str(segment),
                    "window_days": int(cell_window),
                    "service_level_bp": int(bp),
                    "mode": str(mode),
                    "n_scored": len(group),
                    "coverage": round(coverage, 4),
                    "mean_error": round(float((group["actual"] - group["expected"]).mean()), 4),
                    "mean_expected": round(float(group["expected"].mean()), 4),
                }
                cell["outside_tolerance"] = (
                    len(group) >= MIN_SCORED and abs(coverage - alpha) > TOLERANCE
                )
                cells.append(cell)
                if mode == "M2" and cell["outside_tolerance"]:
                    demoted.append(
                        {k: cell[k] for k in ("segment", "window_days", "service_level_bp")}
                    )
        metrics = {
            "n_runs": len(runs),
            "n_lines": len(lines),
            "counts": counts,
            "cells": cells,
            "demoted": demoted,
            "lines": scored[:500],
            "runtime_seconds": round(time.perf_counter() - clock, 2),
        }
        with transaction(factory) as session:
            session.add(
                ModelRun(
                    id=run_id,
                    kind="monitoring",
                    status="succeeded",
                    model="kalman_ll_s7",
                    dataset_id=dataset_id,
                    cutoff_day=dataset.last_day,
                    code_version=batch.code_version(),
                    config=run_config,
                    metrics=metrics,
                    started_at=started,
                    finished_at=batch._now(),
                )
            )
    return run_id
