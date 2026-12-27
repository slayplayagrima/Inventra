"""Datasets, runs and background jobs: what exists and where every number came from."""

from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import select

from inventra.api.deps import RunnerDep, SessionDep, SettingsDep
from inventra.api.schemas import (
    DatasetDetail,
    DatasetOut,
    ForecastJobIn,
    JobOut,
    MonitoringJobIn,
    RunOut,
    ValidationJobIn,
)
from inventra.db.models import Dataset, ModelRun
from inventra.services.jobs import (
    JobBusyError,
    MonitoringRequest,
    PipelineRequest,
    ValidationRequest,
)

router = APIRouter(prefix="/api/v1", tags=["provenance"])


@router.get("/datasets")
def list_datasets(session: SessionDep) -> list[DatasetOut]:
    """Every dataset, newest first."""
    rows = session.scalars(select(Dataset).order_by(Dataset.loaded_at.desc()))
    return [DatasetOut.model_validate(d) for d in rows]


@router.get("/datasets/{dataset_id}")
def get_dataset(dataset_id: str, session: SessionDep) -> DatasetDetail:
    """One dataset with its import gap report."""
    dataset = session.get(Dataset, dataset_id)
    if dataset is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no dataset with that id")
    return DatasetDetail.model_validate(dataset)


@router.get("/runs")
def list_runs(
    session: SessionDep,
    kind: Literal["forecast", "calibration", "recommendation", "validation", "monitoring"]
    | None = None,
    dataset_id: str | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> list[RunOut]:
    """Runs (succeeded and failed), newest first."""
    query = select(ModelRun).order_by(ModelRun.started_at.desc(), ModelRun.id).limit(limit)
    if kind is not None:
        query = query.where(ModelRun.kind == kind)
    if dataset_id is not None:
        query = query.where(ModelRun.dataset_id == dataset_id)
    return [RunOut.model_validate(r) for r in session.scalars(query)]


@router.get("/runs/{run_id}")
def get_run(run_id: str, session: SessionDep) -> RunOut:
    """One run with its configuration, metrics and parents."""
    run = session.get(ModelRun, run_id)
    if run is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no run with that id")
    return RunOut.model_validate(run)


@router.post("/jobs/forecast", status_code=status.HTTP_202_ACCEPTED)
def start_forecast_job(
    body: ForecastJobIn, session: SessionDep, runner: RunnerDep, settings: SettingsDep
) -> JobOut:
    """Fit forecasts and compute recommendations in the background (one job at a time)."""
    dataset = session.get(Dataset, body.dataset_id)
    if dataset is None or dataset.n_series == 0:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no loaded dataset with that id")
    try:
        job = runner.submit(
            PipelineRequest(
                dataset_id=body.dataset_id,
                calibration_run_id=body.calibration_run_id,
                case_pack=body.case_pack,
                seed_demo_stock=body.seed_demo_stock,
                planner=body.planner,
                service_level=body.service_level,
                validation_run_id=body.validation_run_id,
                monitoring_run_id=body.monitoring_run_id,
                min_observed_days=settings.min_observed_days,
            )
        )
    except JobBusyError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    return JobOut.model_validate(job)


def _loaded(session: SessionDep, dataset_id: str) -> None:
    dataset = session.get(Dataset, dataset_id)
    if dataset is None or dataset.n_series == 0:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no loaded dataset with that id")


@router.post("/jobs/validation", status_code=status.HTTP_202_ACCEPTED)
def start_validation_job(
    body: ValidationJobIn, session: SessionDep, runner: RunnerDep, settings: SettingsDep
) -> JobOut:
    """Check the served model's window uncertainty on the dataset's own history (rolling weekly
    origins, gates for mode M2) in the background."""
    _loaded(session, body.dataset_id)
    try:
        job = runner.submit(
            ValidationRequest(body.dataset_id, min_observed_days=settings.min_observed_days)
        )
    except JobBusyError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    return JobOut.model_validate(job)


@router.post("/jobs/monitoring", status_code=status.HTTP_202_ACCEPTED)
def start_monitoring_job(body: MonitoringJobIn, session: SessionDep, runner: RunnerDep) -> JobOut:
    """Score earlier supply-planner lines against the dataset's newer sales in the background."""
    _loaded(session, body.dataset_id)
    try:
        job = runner.submit(MonitoringRequest(body.dataset_id, body.recommendation_run_ids))
    except JobBusyError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    return JobOut.model_validate(job)


@router.get("/jobs")
def list_jobs(runner: RunnerDep) -> list[JobOut]:
    """Jobs this process remembers (lost on restart; the runs they wrote are not)."""
    return [JobOut.model_validate(j) for j in runner.list()]


@router.get("/jobs/{job_id}")
def get_job(job_id: str, runner: RunnerDep) -> JobOut:
    """One job's status and the runs it produced."""
    job = runner.get(job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no job with that id in this process")
    return JobOut.model_validate(job)
