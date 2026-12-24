"""End to end: import, forecast job, order list and forecast CSVs anchored on one run."""

import csv
import io

import pytest
from api_support import (
    HEADERS,
    Api,
    api,
    fixture_bytes,
    import_calibration,
    import_sales,
    import_stock,
    sales_frame,
    upload_sales,
)

from inventra.services.exports import safe_cell, to_csv

__all__ = ["api"]


def _rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text)))


def _run_pipeline(api: Api, items: tuple[str, ...] = ("A", "B", "C")) -> dict[str, str]:
    dataset = import_sales(api, sales_frame(items)).json()["dataset_id"]
    stock = f"store_id,item_id,on_hand\nS1,{items[0]},2\nS2,{items[1]},40\n".encode()
    assert import_stock(api, dataset, stock).status_code == 201
    assert import_calibration(api).status_code == 201
    started = api.client.post(
        "/api/v1/jobs/forecast", headers=HEADERS, json={"dataset_id": dataset}
    )
    assert started.status_code == 202, started.text
    job_id = started.json()["id"]
    api.runner.wait(job_id, timeout=120)
    job = api.client.get(f"/api/v1/jobs/{job_id}", headers=HEADERS).json()
    assert job["status"] == "succeeded", job
    return {"dataset": dataset, **job["result"]}


def test_order_list_covers_every_series_with_reasons(api: Api) -> None:
    result = _run_pipeline(api)
    run = result["recommendation_run_id"]
    response = api.client.get(
        f"/api/v1/exports/{run}/orders.csv",
        headers=HEADERS,
        params={"lead_time_days": 7, "service_level": 0.95},
    )
    assert response.status_code == 200
    assert response.headers["x-inventra-forecast-run"] == result["forecast_run_id"]
    assert response.headers["x-inventra-dataset"] == result["dataset"]
    rows = _rows(response.text)
    ok = [r for r in rows if r["status"] == "ok"]
    assert {(r["store_id"], r["item_id"]) for r in ok} == {("S1", "A"), ("S2", "B")}
    assert all(r["calibration_status"] == "transferred" for r in ok)
    assert {r["calibration_status_on_benchmark"] for r in ok} == {"not_validated"}
    assert all("not validated on this dataset" in r["warnings"] for r in ok)
    assert all(r["stock_source"] == "import" for r in ok)
    assert sum(r["status"] == "no stock position" for r in rows) == 4
    assert {r["order_quantity"] for r in rows if r["status"] != "ok"} == {""}


def test_order_list_lists_weighed_items_without_a_quantity(api: Api) -> None:
    dataset = upload_sales(api, "lines_kg.csv", missing_day_policy="zero", format="lines")
    assert dataset.status_code == 201, dataset.text
    dataset_id = dataset.json()["dataset_id"]
    assert import_stock(api, dataset_id, fixture_bytes("stock_kg.csv")).status_code == 201
    assert import_calibration(api).status_code == 201
    started = api.client.post(
        "/api/v1/jobs/forecast", headers=HEADERS, json={"dataset_id": dataset_id}
    )
    assert started.status_code == 202, started.text
    api.runner.wait(started.json()["id"], timeout=120)
    job = api.client.get(f"/api/v1/jobs/{started.json()['id']}", headers=HEADERS).json()
    assert job["status"] == "succeeded", job
    response = api.client.get(
        f"/api/v1/exports/{job['result']['recommendation_run_id']}/orders.csv",
        headers=HEADERS,
        params={"lead_time_days": 7, "service_level": 0.95},
    )
    assert response.status_code == 200, response.text
    weighed = [r for r in _rows(response.text) if r["status"] == "unit not calibrated"]
    assert [r["item_id"] for r in weighed] == ["MILK", "ONION"]
    assert {r["order_quantity"] for r in weighed} == {""}
    assert {r["safety_stock"] for r in weighed} == {""}


def test_forecast_export_uses_the_parent_forecast_run(api: Api) -> None:
    result = _run_pipeline(api)
    response = api.client.get(
        f"/api/v1/exports/{result['recommendation_run_id']}/forecasts.csv", headers=HEADERS
    )
    rows = _rows(response.text)
    assert len(rows) == 6 * 28
    assert rows[0]["day"] == "2024-04-10" and rows[0]["h"] == "1"
    run = api.client.get(f"/api/v1/runs/{result['forecast_run_id']}", headers=HEADERS).json()
    assert run["kind"] == "forecast" and run["config"]["unpriced_mask"].startswith("not applied")


def test_unsupported_settings_and_unknown_runs_are_404(api: Api) -> None:
    result = _run_pipeline(api)
    run = result["recommendation_run_id"]
    bad = api.client.get(
        f"/api/v1/exports/{run}/orders.csv", headers=HEADERS, params={"lead_time_days": 5}
    )
    assert bad.status_code == 404 and "supported" in bad.json()["detail"]
    assert api.client.get("/api/v1/exports/nope/orders.csv", headers=HEADERS).status_code == 404


def test_spreadsheet_formulas_in_ids_are_neutralised(api: Api) -> None:
    result = _run_pipeline(api, items=("=HYPERLINK(1)", "+SUM(A1)", "@cmd"))
    response = api.client.get(
        f"/api/v1/exports/{result['recommendation_run_id']}/orders.csv", headers=HEADERS
    )
    items = {r["item_id"] for r in _rows(response.text)}
    assert items == {"'=HYPERLINK(1)", "'+SUM(A1)", "'@cmd"}


@pytest.mark.parametrize("prefix", ["=", "+", "-", "@", "\t", "\r"])
def test_safe_cell_escapes_every_formula_prefix(prefix: str) -> None:
    assert safe_cell(f"{prefix}1+1") == f"'{prefix}1+1"
    assert safe_cell(-3.5) == -3.5
    assert to_csv(["a"], [[f"{prefix}x"]]).splitlines()[1].lstrip('"').startswith("'")


def test_a_second_job_while_one_runs_gets_409(api: Api) -> None:
    dataset = import_sales(api, sales_frame()).json()["dataset_id"]
    assert api.runner._lock.acquire(blocking=False)
    try:
        response = api.client.post(
            "/api/v1/jobs/forecast", headers=HEADERS, json={"dataset_id": dataset}
        )
    finally:
        api.runner._lock.release()
    assert response.status_code == 409


def test_a_job_without_stock_fails_and_says_why(api: Api) -> None:
    dataset = import_sales(api, sales_frame()).json()["dataset_id"]
    import_calibration(api)
    job = api.client.post("/api/v1/jobs/forecast", headers=HEADERS, json={"dataset_id": dataset})
    api.runner.wait(job.json()["id"], timeout=120)
    state = api.client.get(f"/api/v1/jobs/{job.json()['id']}", headers=HEADERS).json()
    assert state["status"] == "failed" and "stock position" in state["error"]
