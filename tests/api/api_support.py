"""Fixtures and data builders shared by the API tests (imported by each test module)."""

import json
import secrets
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from inventra.api.app import create_app
from inventra.config import Settings
from inventra.db.migrate import upgrade
from inventra.db.session import make_engine, session_factory
from inventra.services.jobs import JobRunner

# Generated per test session: no key-like literal in the repository (keeps gitleaks clean).
API_KEY = secrets.token_urlsafe(24)
HEADERS = {"X-API-Key": API_KEY}
FIXTURES = Path(__file__).resolve().parents[1] / "ingest" / "fixtures"
START = pd.Timestamp("2024-01-01")
DAYS = 100


@dataclass
class Api:
    """A test client plus the objects behind it."""

    client: TestClient
    runner: JobRunner
    settings: Settings


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "database_url": f"sqlite:///{tmp_path / 'api.db'}",
        "api_key": SecretStr(API_KEY),
        "max_upload_mb": 1,
        "data_dir": tmp_path,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


def build_api(settings: Settings) -> Api:
    upgrade(settings.database_url)
    factory = session_factory(make_engine(settings.database_url))
    runner = JobRunner(factory)
    client = TestClient(create_app(settings, factory, runner), raise_server_exceptions=False)
    return Api(client=client, runner=runner, settings=settings)


@pytest.fixture
def api(tmp_path: Path) -> Iterator[Api]:
    """A migrated database and an app with an API key and a 1 MB upload limit."""
    built = build_api(make_settings(tmp_path))
    with built.client:
        yield built


def sales_frame(items: tuple[str, ...] = ("A", "B", "C")) -> pd.DataFrame:
    """Complete daily rows for two stores, with deterministic Poisson units and no prices."""
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        [
            {
                "date": (START + pd.Timedelta(days=d)).strftime("%Y-%m-%d"),
                "store_id": store,
                "item_id": item,
                "units": int(rng.poisson(4)),
            }
            for store in ("S1", "S2")
            for item in items
            for d in range(DAYS)
        ]
    )


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode()


def calibration_bytes(dataset_hash: str = "benchmark0000") -> bytes:
    """A small calibration export (all segments, L in {2, 7}, four service levels)."""
    status = {0.8: "not_checked", 0.9: "validated", 0.95: "not_validated", 0.98: "not_checked"}
    entries = [
        {
            "model": "kalman_ll_s7",
            "segment": segment,
            "lead_time_days": lead,
            "review_days": 7,
            "service_level": alpha,
            "error_quantile": 0.5 + alpha,
            "status": state,
            "overall_coverage": alpha,
            "segment_coverage": alpha,
            "n_calibration_windows": 100,
        }
        for segment in ("smooth", "erratic", "intermittent", "lumpy", "all")
        for lead in (2, 7)
        for alpha, state in status.items()
    ]
    payload = {"dataset_hash": dataset_hash, "source": "test", "scope": "test", "entries": entries}
    return json.dumps(payload).encode()


def import_sales(api: Api, frame: pd.DataFrame, policy: str = "missing") -> Any:
    return api.client.post(
        "/api/v1/imports/sales",
        headers=HEADERS,
        files={"file": ("sales.csv", csv_bytes(frame), "text/csv")},
        data={"missing_day_policy": policy},
    )


def fixture_bytes(name: str) -> bytes:
    """A hand-written fixture file from tests/ingest/fixtures."""
    return (FIXTURES / name).read_bytes()


def upload_sales(api: Api, name: str, path: str = "/api/v1/imports/sales", **form: str) -> Any:
    """Post a fixture file to a sales endpoint with the given form fields."""
    return api.client.post(
        path,
        headers=HEADERS,
        files={"file": (name, fixture_bytes(name), "application/octet-stream")},
        data=form,
    )


def import_stock(api: Api, dataset_id: str, body: bytes) -> Any:
    return api.client.post(
        "/api/v1/imports/stock",
        headers=HEADERS,
        files={"file": ("stock.csv", body, "text/csv")},
        data={"dataset_id": dataset_id},
    )


def import_calibration(api: Api, body: bytes | None = None) -> Any:
    return api.client.post(
        "/api/v1/imports/calibration",
        headers=HEADERS,
        files={"file": ("calibration.json", body or calibration_bytes(), "application/json")},
    )
