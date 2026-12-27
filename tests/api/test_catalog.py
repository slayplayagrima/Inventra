"""Catalog and supply endpoints, on the real Online Retail II store and items."""

import csv
import io
import json
from pathlib import Path
from typing import Any

from api_support import HEADERS, RETAIL, Api, api, import_calibration, import_retail, retail_bytes

__all__ = ["api"]

CATALOG = Path(__file__).resolve().parents[1] / "ingest" / "fixtures" / "catalog"
ITEMS = RETAIL.with_name("items.csv")
ITEM_MAPPING = json.dumps({"item_id": "StockCode", "name": "Description"})


def _post(api: Api, kind: str, body: bytes, preview: bool = False, **form: str) -> Any:
    path = f"/api/v1/catalog/{kind}" + ("/preview" if preview else "")
    return api.client.post(
        path, headers=HEADERS, files={"file": (f"{kind}.csv", body, "text/csv")}, data=form
    )


def _load(api: Api) -> None:
    assert import_retail(api).status_code == 201  # creates the store UK_ONLINE
    steps = [
        ("items", ITEMS.read_bytes(), {"column_mapping": ITEM_MAPPING}),
        ("suppliers", (CATALOG / "suppliers.csv").read_bytes(), {}),
        ("supplier-items", (CATALOG / "supplier_items.csv").read_bytes(), {}),
        ("item-aliases", (CATALOG / "item_aliases.csv").read_bytes(), {}),
        ("open-orders", (CATALOG / "open_orders.csv").read_bytes(), {"as_of_day": "2011-08-30"}),
        ("stock-counts", (CATALOG / "stock_counts.csv").read_bytes(), {"as_of_day": "2011-08-30"}),
    ]
    for kind, body, form in steps:
        response = _post(api, kind, body, **form)
        assert response.status_code == 201, (kind, response.text)
        assert response.json()["kind"] == kind


def test_catalog_files_load_and_read_back(api: Api) -> None:
    _load(api)
    items = api.client.get("/api/v1/catalog/items", headers=HEADERS).json()
    assert [i["item_id"] for i in items] == ["20725", "21212", "22386", "22993", "72760B", "82482"]
    detail = api.client.get("/api/v1/catalog/items/20725", headers=HEADERS)
    assert detail.status_code == 200
    body = detail.json()
    assert body["name"] == "LUNCH BAG RED RETROSPOT"
    assert [s["supplier_id"] for s in body["suppliers"]] == ["SUP_A", "SUP_B"]
    assert body["suppliers"][0]["pack_size"] == 10.0
    assert body["open_orders"]["lines"][0]["qty_outstanding"] == 40.0
    assert body["stock_counts"][0]["on_hand"] == 35.0
    suppliers = api.client.get("/api/v1/catalog/suppliers", headers=HEADERS).json()
    assert [s["order_weekdays"] for s in suppliers] == ["MON,THU", None]
    imports = api.client.get("/api/v1/catalog/imports", headers=HEADERS).json()
    assert len(imports) == 6 and imports[0]["kind"] == "stock-counts"
    assert imports[0]["report"]["n_inserted"] == 7
    assert api.client.get("/api/v1/catalog/items/NOPE", headers=HEADERS).status_code == 404


def test_refused_files_explain_why_and_store_nothing(api: Api) -> None:
    assert import_retail(api).status_code == 201
    response = _post(api, "stock-counts", b"store_id,item_id,on_hand\nUK_ONLINE,20725,1\n")
    assert response.status_code == 422
    assert response.json()["detail"].startswith("unknown item_id")
    assert api.client.get("/api/v1/catalog/imports", headers=HEADERS).json() == []
    assert _post(api, "unknown-kind", b"a\n1\n").status_code == 422
    unauthenticated = api.client.post(
        "/api/v1/catalog/items", files={"file": ("i.csv", b"item_id,name\nA,x\n", "text/csv")}
    )
    assert unauthenticated.status_code == 401


def test_the_preview_suggests_a_mapping_and_saves_nothing(api: Api) -> None:
    response = _post(api, "items", ITEMS.read_bytes(), preview=True)
    assert response.status_code == 200
    body = response.json()
    assert body["saved"] is False
    assert body["suggested_mapping"] == {"item_id": "StockCode", "name": "Description"}
    assert body["errors"][0]["message"].startswith("columns not found")  # mapping not sent
    mapped = _post(api, "items", ITEMS.read_bytes(), preview=True, column_mapping=ITEM_MAPPING)
    assert mapped.json()["errors"] == [] and len(mapped.json()["sample"]) == 6
    assert api.client.get("/api/v1/catalog/items", headers=HEADERS).json() == []


def test_sales_import_can_apply_the_stored_aliases(api: Api) -> None:
    _load(api)
    relabelled = retail_bytes({"21212": "21212X"})  # the merged code from item_aliases.csv
    split = import_retail(api, relabelled)
    merged = import_retail(api, relabelled, apply_item_aliases="true")
    assert split.status_code == merged.status_code == 201
    assert "item_aliases" not in split.json()["gap_report"]  # not asked: codes kept as sent
    report = merged.json()["gap_report"]
    assert report["item_aliases"]["aliases_applied"] == {"21212X": "21212"}
    original = import_retail(api).json()
    assert merged.json()["dataset_id"] != original["dataset_id"]
    assert merged.json()["n_series"] == original["n_series"]


def test_a_supply_job_orders_by_supplier_terms_and_exports_purchase_orders(api: Api) -> None:
    _load(api)
    dataset = api.client.get("/api/v1/datasets", headers=HEADERS).json()[0]["id"]
    assert import_calibration(api).status_code == 201
    started = api.client.post(
        "/api/v1/jobs/forecast",
        headers=HEADERS,
        json={"dataset_id": dataset, "planner": "supply", "service_level": 0.95},
    )
    assert started.status_code == 202, started.text
    api.runner.wait(started.json()["id"], timeout=120)
    job = api.client.get(f"/api/v1/jobs/{started.json()['id']}", headers=HEADERS).json()
    assert job["status"] == "succeeded", job
    run = job["result"]["recommendation_run_id"]
    orders = api.client.get(f"/api/v1/exports/{run}/orders.csv", headers=HEADERS)
    assert orders.status_code == 200, orders.text
    rows = {r["item_id"]: r for r in csv.DictReader(io.StringIO(orders.text))}
    ok = {item for item, r in rows.items() if r["status"] == "ok"}
    assert ok == {"21212", "22386", "72760B"}  # the SUP_A items but 20725
    # 20725: 52 counted on 23 Aug, 180 sold since and nothing received, but 35 counted on 30 Aug
    assert rows["20725"]["status"] == "count this item"
    first = rows["20725"]
    assert (first["supplier_id"], first["pack_size"], first["moq"]) == ("SUP_A", "10.0", "20.0")
    assert first["lead_time_days"] == "5" and first["review_days"] == "4"
    assert first["on_order_source"] == "open orders as of 2011-08-30"
    assert first["stock_counted_on"] == "2011-08-30"
    assert float(first["order_quantity"]) % 10 == 0
    assert first["calibration_status"] == "transferred"
    assert first["calibration_status_on_benchmark"] == "not_validated"  # 0.95 in the test export
    assert (first["mode"], first["stock_check"]) == ("M1", "count_mismatch")  # transferred
    assert float(first["order_quantity"]) == 0.0
    assert rows["21212"]["stock_check"] == "ok"
    # 22993 and 82482 are SUP_B (lead 10 days, review 7: W = 17, beyond W = 14)
    assert rows["22993"]["status"] == rows["82482"]["status"] == "lead time beyond calibration"
    assert set(rows) == {"20725", "21212", "22386", "22993", "72760B", "82482"}
    with_lead = api.client.get(
        f"/api/v1/exports/{run}/orders.csv",
        headers=HEADERS,
        params={"service_level": 0.9},
    )
    assert with_lead.status_code == 404 and "0.95" in with_lead.json()["detail"]
    purchase = api.client.get(f"/api/v1/exports/{run}/purchase-orders.csv", headers=HEADERS)
    assert purchase.status_code == 200, purchase.text
    blocks = list(csv.DictReader(io.StringIO(purchase.text)))
    totals = [r for r in blocks if r["row_type"] == "total"]
    assert totals and all(r["store_id"] == "UK_ONLINE" for r in totals)
    for total in totals:
        lines = [
            r
            for r in blocks
            if r["row_type"] == "line" and r["supplier_id"] == total["supplier_id"]
        ]
        assert lines and all(float(r["order_quantity"]) > 0 for r in lines)
        value = sum(float(r["order_value"]) for r in lines if r["order_value"])
        assert float(total["order_value"]) == round(value, 2)
        if total["min_order_value"]:
            shortfall = max(float(total["min_order_value"]) - value, 0.0)
            assert float(total["shortfall"]) == round(shortfall, 2)


def _job(api: Api, path: str, body: dict[str, Any]) -> dict[str, Any]:
    started = api.client.post(f"/api/v1/jobs/{path}", headers=HEADERS, json=body)
    assert started.status_code == 202, started.text
    api.runner.wait(started.json()["id"], timeout=120)
    job = api.client.get(f"/api/v1/jobs/{started.json()['id']}", headers=HEADERS).json()
    assert job["status"] == "succeeded", job
    return dict(job)


def test_validation_and_monitoring_jobs_feed_the_supply_job(api: Api) -> None:
    _load(api)
    dataset = api.client.get("/api/v1/datasets", headers=HEADERS).json()[0]["id"]
    assert import_calibration(api).status_code == 201
    validation = _job(api, "validation", {"dataset_id": dataset})
    assert validation["kind"] == "validation"
    run_id = validation["result"]["validation_run_id"]
    run = api.client.get(f"/api/v1/runs/{run_id}", headers=HEADERS).json()
    assert run["kind"] == "validation" and run["metrics"]["n_validated_cells"] == 0
    listed = api.client.get("/api/v1/runs", headers=HEADERS, params={"kind": "validation"})
    assert [r["id"] for r in listed.json()] == [run_id]
    # the supply job picks up the dataset's validation run by itself
    supply = _job(
        api, "forecast", {"dataset_id": dataset, "planner": "supply", "service_level": 0.9}
    )
    assert supply["result"]["validation_run_id"] == run_id
    monitoring = _job(api, "monitoring", {"dataset_id": dataset})
    assert monitoring["kind"] == "monitoring"
    scored = api.client.get(
        f"/api/v1/runs/{monitoring['result']['monitoring_run_id']}", headers=HEADERS
    ).json()
    assert scored["metrics"]["counts"]["scored"] == 0  # no sales after the run yet
    missing = api.client.post(
        "/api/v1/jobs/validation", headers=HEADERS, json={"dataset_id": "nope"}
    )
    assert missing.status_code == 404


def test_purchase_orders_need_a_supply_run(api: Api) -> None:
    assert (
        api.client.get("/api/v1/exports/nope/purchase-orders.csv", headers=HEADERS).status_code
        == 404
    )
