"""Sales, stock and calibration uploads: validation, idempotence and size limits."""

from api_support import (
    HEADERS,
    RETAIL,
    RETAIL_EMPTY_DAYS,
    RETAIL_STORE,
    Api,
    api,
    calibration_bytes,
    daily_frame,
    fixture_bytes,
    import_calibration,
    import_retail,
    import_sales,
    import_stock,
    upload_sales,
)

__all__ = ["api"]


def test_sales_import_creates_a_content_addressed_dataset(api: Api) -> None:
    first = import_sales(api, daily_frame())
    assert first.status_code == 201, first.text
    body = first.json()
    assert body["created"] is True and body["n_series"] == 6
    assert body["gap_report"]["day_status_counts"]["observed"] == 6 * 20
    again = import_sales(api, daily_frame())
    assert again.json()["dataset_id"] == body["dataset_id"] and again.json()["created"] is False
    other_policy = import_sales(api, daily_frame(), policy="zero")
    assert other_policy.json()["dataset_id"] != body["dataset_id"]


def test_the_policy_is_required(api: Api) -> None:
    response = api.client.post(
        "/api/v1/imports/sales",
        headers=HEADERS,
        files={"file": ("sales.csv", b"date,store_id,item_id,units\n", "text/csv")},
    )
    assert response.status_code == 422


def test_a_rejected_file_explains_why(api: Api) -> None:
    frame = daily_frame()
    frame.loc[5, "units"] = -3
    response = import_sales(api, frame)
    assert response.status_code == 422
    assert "units must be a whole number" in response.json()["detail"]
    assert response.json()["details"]["rows"] == [6]


def test_store_gaps_over_the_allowance_are_rejected(api: Api) -> None:
    # Real data: undeclared, the retailer's closed Saturdays exceed the default allowance (7).
    response = import_retail(api, closed_weekdays="")
    assert response.status_code == 422
    assert response.json()["details"]["stores"] == {RETAIL_STORE: RETAIL_EMPTY_DAYS}
    declared = import_retail(api)
    assert declared.status_code == 201, declared.text
    report = declared.json()["gap_report"]
    assert report["closed_weekdays"] == ["SAT"]
    assert report["lines"]["return_bill_prefix"] == "C"


def test_the_preview_suggests_closing_days_and_the_return_prefix(api: Api) -> None:
    response = api.client.post(
        "/api/v1/imports/sales/preview",
        headers=HEADERS,
        files={"file": ("lines.csv", RETAIL.read_bytes(), "text/csv")},
        data={"format": "lines", "timezone": "Europe/London"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["suggested_closed_weekdays"] == ["SAT"]
    assert body["suggested_return_bill_prefix"] == "C"
    assert body["suggested_mapping"]["item_id"] == "StockCode"


def test_uploads_above_the_size_limit_get_413(api: Api) -> None:
    big = b"date,store_id,item_id,units\n" + b"2024-01-01,S1,A,1\n" * 70_000
    assert len(big) > 1024 * 1024 + 64 * 1024
    response = api.client.post(
        "/api/v1/imports/sales",
        headers=HEADERS,
        files={"file": ("big.csv", big, "text/csv")},
        data={"missing_day_policy": "zero"},
    )
    assert response.status_code == 413


def test_stock_import_maps_store_and_item(api: Api) -> None:
    dataset = import_sales(api, daily_frame()).json()["dataset_id"]
    ok = import_stock(api, dataset, b"store_id,item_id,on_hand,on_order\nS1,A,12,0\nS2,B,3,5\n")
    assert ok.status_code == 201 and ok.json()["rows"] == 2
    unknown = import_stock(api, dataset, b"store_id,item_id,on_hand\nS1,ZZ,1\n")
    assert unknown.status_code == 422 and unknown.json()["details"]["pairs"] == ["S1:ZZ"]
    missing = import_stock(api, "nope", b"store_id,item_id,on_hand\nS1,A,1\n")
    assert missing.status_code == 404


def test_calibration_import_and_validation(api: Api) -> None:
    ok = import_calibration(api)
    assert ok.status_code == 201
    assert ok.json()["dataset_id"] == "benchmark0000"
    bad = import_calibration(api, calibration_bytes().replace(b'"validated"', b'"great"'))
    assert bad.status_code == 422 and bad.json()["detail"] == "invalid file content"


def test_excel_and_bill_line_files_import_with_their_options(api: Api) -> None:
    excel = upload_sales(api, "daily.xlsx", missing_day_policy="zero", sheet="Sales")
    assert excel.status_code == 201, excel.text
    assert excel.json()["gap_report"]["file"]["file_type"] == "xlsx"
    lines = upload_sales(
        api,
        "lines_returns.csv",
        missing_day_policy="zero",
        format="lines",
        timezone="Asia/Kolkata",
    )
    assert lines.status_code == 201, lines.text
    report = lines.json()["gap_report"]
    assert report["format"] == "lines" and report["returns"]["units_returned"] == 2.0
    detail = api.client.get(f"/api/v1/datasets/{lines.json()['dataset_id']}", headers=HEADERS)
    assert detail.json()["import_format"] == "lines"
    assert detail.json()["import_options"]["timezone"] == "Asia/Kolkata"


def test_import_options_are_validated(api: Api) -> None:
    no_zone = upload_sales(api, "lines_returns.csv", missing_day_policy="zero", format="lines")
    assert no_zone.status_code == 422
    assert "need timezone" in no_zone.json()["detail"]
    bad_format = upload_sales(
        api, "daily_ddmm.csv", missing_day_policy="zero", date_format="DD/MM/YY"
    )
    assert bad_format.status_code == 422
    ambiguous = upload_sales(api, "daily_ddmm.csv", missing_day_policy="zero")
    assert ambiguous.status_code == 422 and "ambiguous" in ambiguous.json()["detail"]
    day_first = upload_sales(
        api, "daily_ddmm.csv", missing_day_policy="zero", date_format="DD/MM/YYYY"
    )
    assert day_first.status_code == 201
    assert day_first.json()["gap_report"]["first_day"] == "2025-04-03"


def test_preview_suggests_a_mapping_and_saves_nothing(api: Api) -> None:
    response = upload_sales(
        api, "export_headers.csv", path="/api/v1/imports/sales/preview", format="lines"
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["saved"] is False and body["errors"] == []
    assert body["suggested_mapping"]["units"] == "Qty"
    assert len(body["sample"]) == 3
    assert api.client.get("/api/v1/datasets", headers=HEADERS).json() == []
    unauthorised = api.client.post(
        "/api/v1/imports/sales/preview",
        files={"file": ("x.csv", b"date,store_id,item_id,units\n", "text/csv")},
    )
    assert unauthorised.status_code == 401


def test_weighed_items_get_forecasts_but_no_recommendation(api: Api) -> None:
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
    run = api.client.get(
        f"/api/v1/runs/{job['result']['recommendation_run_id']}", headers=HEADERS
    ).json()
    skipped = run["metrics"]["unit_not_calibrated"]
    assert skipped["count"] == 2
    assert [s.rsplit(":", 1)[1] for s in skipped["series"]] == ["MILK", "ONION"]
    assert run["metrics"]["insufficient_history"]["count"] == 1  # EGG12: 2 days < 56
