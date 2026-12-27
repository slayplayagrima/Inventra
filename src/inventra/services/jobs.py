"""Background jobs for the API: forecast + recommendation, validation and monitoring.

One job at a time per **process**: a `threading.Lock` guards the pipeline, and a second request
while a job runs is refused (the API answers 409). The job registry lives in memory, so it is
lost on restart and is not shared between processes or replicas. That is enough for the single
container of the hosted demo; running several workers or replicas would need a shared queue and
lock (for example a database row lock or Redis) instead. The runs a job writes are durable: they
are ordinary immutable model runs in the database, whatever happens to the registry.
"""

import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from sqlalchemy.orm import Session, sessionmaker

from inventra.config import PipelineConfig
from inventra.db import repository
from inventra.services import batch, monitoring, validation

JobStatus = Literal["running", "succeeded", "failed"]
MAX_JOBS_KEPT = 200


class JobBusyError(RuntimeError):
    """Another job is running in this process."""


@dataclass
class Job:
    """One pipeline job as seen through the API."""

    id: str
    kind: str
    dataset_id: str
    status: JobStatus = "running"
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime | None = None
    result: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass(frozen=True)
class PipelineRequest:
    """What a forecast + recommendation job should do."""

    dataset_id: str
    calibration_run_id: str | None = None
    case_pack: int = 1
    min_observed_days: int = batch.MIN_OBSERVED_DAYS
    seed_demo_stock: bool = False
    planner: Literal["grid", "supply"] = "grid"
    service_level: float = 0.95
    validation_run_id: str | None = None
    monitoring_run_id: str | None = None


@dataclass(frozen=True)
class ValidationRequest:
    """Validate the served model's window uncertainty on one dataset's own history."""

    dataset_id: str
    min_observed_days: int = batch.MIN_OBSERVED_DAYS


@dataclass(frozen=True)
class MonitoringRequest:
    """Score earlier supply-planner lines on a dataset with newer sales."""

    dataset_id: str
    recommendation_run_ids: list[str] | None = None


class JobRunner:
    """Runs at most one pipeline job at a time in a background thread (single process only)."""

    def __init__(self, factory: sessionmaker[Session], config: PipelineConfig | None = None):
        self.factory = factory
        self.config = config or PipelineConfig()
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._threads: dict[str, threading.Thread] = {}

    def get(self, job_id: str) -> Job | None:
        """A job by id, if this process still remembers it."""
        return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        """Jobs this process remembers, newest first."""
        return sorted(self._jobs.values(), key=lambda job: job.created_at, reverse=True)

    def wait(self, job_id: str, timeout: float | None = None) -> Job | None:
        """Block until a job finishes (used by tests and the import helper)."""
        thread = self._threads.get(job_id)
        if thread is not None:
            thread.join(timeout)
        return self._jobs.get(job_id)

    def submit(self, request: PipelineRequest | ValidationRequest | MonitoringRequest) -> Job:
        """Start a job in the background, or raise `JobBusyError` while another one runs."""
        if not self._lock.acquire(blocking=False):
            raise JobBusyError("another job is running; try again when it finishes")
        work: Callable[[], None]
        if isinstance(request, ValidationRequest):
            kind = "validation"
        elif isinstance(request, MonitoringRequest):
            kind = "monitoring"
        else:
            kind = "forecast+recommend"
        job = Job(id=str(uuid.uuid4()), kind=kind, dataset_id=request.dataset_id)
        if isinstance(request, ValidationRequest):
            work = lambda: self._validation(request, job)  # noqa: E731
        elif isinstance(request, MonitoringRequest):
            work = lambda: self._monitoring(request, job)  # noqa: E731
        else:
            work = lambda: self._pipeline(request, job)  # noqa: E731
        self._remember(job)
        thread = threading.Thread(target=self._run, args=(job, work), daemon=True)
        self._threads[job.id] = thread
        try:
            thread.start()
        except BaseException:
            self._lock.release()
            raise
        return job

    def _remember(self, job: Job) -> None:
        self._jobs[job.id] = job
        for old in self.list()[MAX_JOBS_KEPT:]:
            self._jobs.pop(old.id, None)
            self._threads.pop(old.id, None)

    def _run(self, job: Job, work: Callable[[], None]) -> None:
        try:
            work()
            job.status = "succeeded"
        except Exception as exc:
            job.status = "failed"
            job.error = f"{type(exc).__name__}: {exc}"
        finally:
            job.finished_at = datetime.now(UTC)
            self._lock.release()

    def _pipeline(self, request: PipelineRequest, job: Job) -> None:
        calibration_run_id = request.calibration_run_id
        if calibration_run_id is None:
            with self.factory() as session:
                latest = repository.latest_run(session, "calibration")
            if latest is None:
                raise ValueError("no calibration run; import a calibration export first")
            calibration_run_id = latest.id
        forecast_run = batch.run_forecast(self.factory, request.dataset_id, self.config)
        job.result["forecast_run_id"] = forecast_run
        if request.seed_demo_stock:
            job.result["demo_stock_rows"] = batch.seed_demo_stock(self.factory, request.dataset_id)
        validation_run_id = request.validation_run_id
        monitoring_run_id = request.monitoring_run_id
        if request.planner == "supply":
            with self.factory() as session:
                if validation_run_id is None:
                    latest = repository.latest_run(session, "validation", request.dataset_id)
                    validation_run_id = None if latest is None else latest.id
                if monitoring_run_id is None:
                    latest = repository.latest_run(session, "monitoring", request.dataset_id)
                    monitoring_run_id = None if latest is None else latest.id
        job.result["recommendation_run_id"] = batch.run_recommendations(
            self.factory,
            forecast_run,
            calibration_run_id,
            case_pack=request.case_pack,
            min_observed_days=request.min_observed_days,
            planner=request.planner,
            service_level=request.service_level,
            validation_run_id=validation_run_id,
            monitoring_run_id=monitoring_run_id,
        )
        job.result["calibration_run_id"] = calibration_run_id
        if request.planner == "supply":
            job.result["validation_run_id"] = validation_run_id
            job.result["monitoring_run_id"] = monitoring_run_id

    def _validation(self, request: ValidationRequest, job: Job) -> None:
        job.result["validation_run_id"] = validation.run_validation(
            self.factory, request.dataset_id, self.config, request.min_observed_days
        )

    def _monitoring(self, request: MonitoringRequest, job: Job) -> None:
        job.result["monitoring_run_id"] = monitoring.run_monitoring(
            self.factory, request.dataset_id, request.recommendation_run_ids
        )
