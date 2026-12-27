"""Fixtures and data shared by the API tests (imported by each test module).

Sales data comes from files, never from generators:

- `daily_frame()`: the hand-written daily fixture (2 stores x 3 items x 20 days), for upload
  validation and bookkeeping tests that do not forecast;
- `retail_bytes()`: real bill lines from UCI Online Retail II (tests/fixtures/online_retail_ii),
  for tests that run forecasts, recommendations and exports.
"""

import json
import secrets
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
RETAIL = Path(__file__).resolve().parents[1] / "fixtures" / "online_retail_ii" / "lines.csv"
RETAIL_ITEMS_FILE = RETAIL.with_name("items.csv")
CATALOG = FIXTURES / "catalog"
ITEM_MAPPING = json.dumps({"item_id": "StockCode", "name": "Description"})
RETAIL_STORE = "UK_ONLINE"
RETAIL_ITEMS = ("20725", "21212", "22386", "22993", "72760B", "82482")
RETAIL_FORM = {
    "missing_day_policy": "zero",
    "format": "lines",
    "timezone": "Europe/London",
    "column_mapping": json.dumps(
        {
            "item_id": "StockCode",
            "units": "Quantity",
            "timestamp": "InvoiceDate",
            "sell_price": "Price",
            "bill_id": "Invoice",
        }
    ),
    # The retailer does not trade on Saturdays; cancellations are bills starting with "C".
    "closed_weekdays": "SAT",
    "return_bill_prefix": "C",
}
# Without closed_weekdays, the extract has 19 store-wide days without sales (17 Saturdays and 2
# bank holidays), above the default closure allowance of 7.
RETAIL_EMPTY_DAYS = 19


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


def daily_frame() -> pd.DataFrame:
    """The hand-written daily fixture: every store x item pair recorded on 20 days."""
    return pd.read_csv(
        FIXTURES / "daily_2stores_20days.csv", dtype={"store_id": str, "item_id": str}
    )


def retail_bytes(rename: dict[str, str] | None = None) -> bytes:
    """The Online Retail II extract; `rename` replaces item codes (ids only, never quantities)."""
    frame = pd.read_csv(RETAIL, dtype=str, keep_default_na=False)
    if rename:
        frame["StockCode"] = frame["StockCode"].replace(rename)
    return frame.to_csv(index=False, lineterminator="\n").encode()


def import_retail(api: Api, body: bytes | None = None, **form: str) -> Any:
    return api.client.post(
        "/api/v1/imports/sales",
        headers=HEADERS,
        files={"file": ("lines.csv", body or RETAIL.read_bytes(), "text/csv")},
        data={**RETAIL_FORM, **form},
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


def catalog_post(api: Api, kind: str, body: bytes, preview: bool = False, **form: str) -> Any:
    path = f"/api/v1/catalog/{kind}" + ("/preview" if preview else "")
    return api.client.post(
        path, headers=HEADERS, files={"file": (f"{kind}.csv", body, "text/csv")}, data=form
    )


def load_catalog(api: Api) -> None:
    """The retail extract plus every catalog file of tests/ingest/fixtures/catalog."""
    assert import_retail(api).status_code == 201  # creates the store UK_ONLINE
    steps = [
        ("items", RETAIL_ITEMS_FILE.read_bytes(), {"column_mapping": ITEM_MAPPING}),
        ("suppliers", (CATALOG / "suppliers.csv").read_bytes(), {}),
        ("supplier-items", (CATALOG / "supplier_items.csv").read_bytes(), {}),
        ("item-aliases", (CATALOG / "item_aliases.csv").read_bytes(), {}),
        ("open-orders", (CATALOG / "open_orders.csv").read_bytes(), {"as_of_day": "2011-08-30"}),
        ("stock-counts", (CATALOG / "stock_counts.csv").read_bytes(), {"as_of_day": "2011-08-30"}),
    ]
    for kind, body, form in steps:
        response = catalog_post(api, kind, body, **form)
        assert response.status_code == 201, (kind, response.text)
        assert response.json()["kind"] == kind
