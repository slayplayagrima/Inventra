"""JSON views of a recommendation run: the order list (same rows as orders.csv) and one series."""

import csv
import io
from typing import Any

from api_support import HEADERS, Api, api, import_calibration, load_catalog

from inventra.db.session import make_engine, session_factory
from inventra.services import batch

__all__ = ["api"]


def _supply_run(api: Api) -> str:
    load_catalog(api)
    dataset = api.client.get("/api/v1/datasets", headers=HEADERS).json()[0]["id"]
    assert import_calibration(api).status_code == 201
    started = api.client.post(
        "/api/v1/jobs/forecast",
        headers=HEADERS,
        json={"dataset_id": dataset, "planner": "supply", "service_level": 0.95},
    )
    api.runner.wait(started.json()["id"], timeout=120)
    job = api.client.get(f"/api/v1/jobs/{started.json()['id']}", headers=HEADERS).json()
    assert job["status"] == "succeeded", job
    return str(job["result"]["recommendation_run_id"])


def _csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " | ".join(value)
    return str(value)


def test_the_lines_match_the_order_list_csv(api: Api) -> None:
    run = _supply_run(api)
    body = api.client.get(f"/api/v1/runs/{run}/lines", headers=HEADERS)
    assert body.status_code == 200, body.text
    plan = body.json()
    assert (plan["planner"], plan["service_level"], plan["lead_time_days"]) == (
        "supply",
        0.95,
        None,
    )
    assert plan["settings"] == [{"lead_time_days": None, "service_level": 0.95}]
    orders = api.client.get(f"/api/v1/exports/{run}/orders.csv", headers=HEADERS).text
    rows = list(csv.DictReader(io.StringIO(orders)))
    assert len(rows) == len(plan["lines"]) == 6
    for row, line in zip(rows, plan["lines"], strict=True):
        assert {k: _csv_value(line[k]) for k in row} == row
    by_item = {line["item_id"]: line for line in plan["lines"]}
    assert by_item["20725"]["status"] == "count this item"
    assert by_item["22993"]["status"] == "lead time beyond calibration"
    assert by_item["22993"]["warnings"] == []


def test_one_series_has_its_breakdown_forecast_and_recent_sales(api: Api) -> None:
    run = _supply_run(api)
    lines = api.client.get(f"/api/v1/runs/{run}/lines", headers=HEADERS).json()["lines"]
    series = next(line["series_id"] for line in lines if line["item_id"] == "21212")
    detail = api.client.get(f"/api/v1/runs/{run}/series/{series}", headers=HEADERS)
    assert detail.status_code == 200, detail.text
    body = detail.json()
    assert body["item_name"] and body["unit"] == "piece"
    assert len(body["lines"]) == 1 and body["skipped_reason"] is None
    line = body["lines"][0]
    assert line["mode"] == "M1" and line["stock_check"] == "ok"
    assert line["breakdown"]["quantity_steps"]["order_quantity"] == line["order_quantity"]
    assert len(body["forecast"]) == 28
    assert len(body["history"]) == 56
    assert body["history"][-1]["day"] == "2011-08-30"
    assert body["closed_weekdays"] == ["SAT"]
    saturdays = [d for d in body["history"] if d["day"] in ("2011-08-27", "2011-08-20")]
    assert all(d["units"] in (0.0, None) for d in saturdays)
    # the decoded history equals the dense panel the forecasts were fitted on
    factory = session_factory(make_engine(api.settings.database_url))
    with factory() as session:
        dataset = api.client.get(f"/api/v1/runs/{run}", headers=HEADERS).json()["dataset_id"]
        panel = batch.panel_from_db(session, dataset)
    dense = panel[panel["id"] == series].tail(56)
    assert [d["day"] for d in body["history"]] == [str(d.date()) for d in dense["date"]]
    assert [d["units"] for d in body["history"]] == [
        None if v != v else float(v) for v in dense["sales"]
    ]
    skipped = next(line["series_id"] for line in lines if line["item_id"] == "22993")
    other = api.client.get(f"/api/v1/runs/{run}/series/{skipped}", headers=HEADERS).json()
    assert other["lines"] == [] and other["skipped_reason"] == "lead time beyond calibration"


def test_unknown_runs_and_series_are_404(api: Api) -> None:
    assert api.client.get("/api/v1/runs/nope/lines", headers=HEADERS).status_code == 404
    run = _supply_run(api)
    assert api.client.get(f"/api/v1/runs/{run}/series/nope", headers=HEADERS).status_code == 404
    assert api.client.get(f"/api/v1/runs/{run}/lines").status_code == 401
