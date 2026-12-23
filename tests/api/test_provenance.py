"""Datasets, runs and jobs are listed with provenance and UTC timestamps."""

from datetime import datetime

from api_support import HEADERS, Api, api, import_calibration, import_sales, sales_frame

__all__ = ["api"]


def test_dataset_detail_includes_the_gap_report(api: Api) -> None:
    frame = sales_frame()
    frame = frame[
        ~((frame["store_id"] == "S1") & (frame["item_id"] == "A") & (frame["date"] == "2024-02-01"))
    ]
    dataset = import_sales(api, frame).json()["dataset_id"]
    listed = api.client.get("/api/v1/datasets", headers=HEADERS).json()
    assert [d["id"] for d in listed] == [dataset]
    detail = api.client.get(f"/api/v1/datasets/{dataset}", headers=HEADERS).json()
    assert detail["origin"] == "import" and detail["missing_day_policy"] == "missing"
    assert detail["gap_report"]["day_status_counts"]["item_gap"] == 1
    assert datetime.fromisoformat(detail["loaded_at"]).utcoffset() is not None
    assert api.client.get("/api/v1/datasets/nope", headers=HEADERS).status_code == 404


def test_runs_carry_provenance(api: Api) -> None:
    run_id = import_calibration(api).json()["calibration_run_id"]
    runs = api.client.get("/api/v1/runs", headers=HEADERS, params={"kind": "calibration"}).json()
    assert [r["id"] for r in runs] == [run_id]
    run = runs[0]
    assert run["status"] == "succeeded" and run["code_version"]
    assert len(run["config"]["source_sha256"]) == 64
    assert "numpy" in run["config"]["libraries"]
    assert datetime.fromisoformat(run["finished_at"]).utcoffset() is not None
    assert api.client.get("/api/v1/runs/nope", headers=HEADERS).status_code == 404
    assert api.client.get("/api/v1/jobs/nope", headers=HEADERS).status_code == 404
