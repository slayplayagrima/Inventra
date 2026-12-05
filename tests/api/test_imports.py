"""Sales, stock and calibration uploads: validation, idempotence and size limits."""

from api_support import (
    HEADERS,
    Api,
    api,
    calibration_bytes,
    import_calibration,
    import_sales,
    import_stock,
    sales_frame,
)

__all__ = ["api"]


def test_sales_import_creates_a_content_addressed_dataset(api: Api) -> None:
    first = import_sales(api, sales_frame())
    assert first.status_code == 201, first.text
    body = first.json()
    assert body["created"] is True and body["n_series"] == 6
    assert body["gap_report"]["day_status_counts"]["observed"] == 6 * 100
    again = import_sales(api, sales_frame())
    assert again.json()["dataset_id"] == body["dataset_id"] and again.json()["created"] is False
    other_policy = import_sales(api, sales_frame(), policy="zero")
    assert other_policy.json()["dataset_id"] != body["dataset_id"]


def test_the_policy_is_required(api: Api) -> None:
    response = api.client.post(
        "/api/v1/imports/sales",
        headers=HEADERS,
        files={"file": ("sales.csv", b"date,store_id,item_id,units\n", "text/csv")},
    )
    assert response.status_code == 422


def test_a_rejected_file_explains_why(api: Api) -> None:
    frame = sales_frame()
    frame.loc[5, "units"] = -3
    response = import_sales(api, frame)
    assert response.status_code == 422
    assert "units must be a whole number" in response.json()["detail"]
    assert response.json()["details"]["rows"] == [6]


def test_store_gaps_over_the_allowance_are_rejected(api: Api) -> None:
    frame = sales_frame()
    dates = {f"2024-02-{d:02d}" for d in range(1, 10)}
    frame = frame[~((frame["store_id"] == "S1") & frame["date"].isin(dates))]
    response = import_sales(api, frame, policy="zero")
    assert response.status_code == 422
    assert response.json()["details"]["stores"] == {"S1": 9}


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
    dataset = import_sales(api, sales_frame()).json()["dataset_id"]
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
