"""Catalog and supply endpoints, on the real Online Retail II store and items."""

import json
from pathlib import Path
from typing import Any

from api_support import HEADERS, RETAIL, Api, api, import_retail, retail_bytes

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
