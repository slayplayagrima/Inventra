"""Convert the prepared M5 sample panel into the API's sales import CSV, and optionally upload it.

The hosted instance starts empty and the M5 data is never baked into the image. This helper
writes the long CSV the API accepts (date, store_id, item_id, units, sell_price, dept_id, cat_id,
state_id) from a prepared panel, and with --api-url it also imports the sales, the calibration
export and starts a forecast job with labelled demo stock.

Run from the repository root (httpx is a dev dependency):

    uv run python scripts/m5_to_import_csv.py \
        --panel data/processed/m5_panel_<hash12>.parquet --out data/processed/m5_import.csv

    INVENTRA_API_KEY=... uv run python scripts/m5_to_import_csv.py \
        --panel data/processed/m5_panel_<hash12>.parquet --out data/processed/m5_import.csv \
        --api-url http://127.0.0.1:8000 \
        --calibration artifacts/inventory_calibration_<hash12>.json

Rows before each item's first sale are left out (they become "prelaunch" days, masked exactly
as the batch pipeline masks them). After that M5 rows are complete, so the missing-day policy
makes no difference to the data; "zero" is used. Days without a sell price have an empty price.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

COLUMNS = ["date", "store_id", "item_id", "units", "sell_price", "dept_id", "cat_id", "state_id"]


def convert(panel_path: Path, out: Path) -> int:
    """Write the import CSV; returns the number of rows."""
    panel = pd.read_parquet(
        panel_path,
        columns=[
            "date",
            "store_id",
            "item_id",
            "sales",
            "sell_price",
            "dept_id",
            "cat_id",
            "state_id",
        ],
    )
    frame = panel.rename(columns={"sales": "units"}).sort_values(["store_id", "item_id", "date"])
    # M5 records zeros before an item's first sale. The pipeline masks those days as pre-launch
    # either way, so they are left out (an absent leading row is "prelaunch" in the import).
    launched = (frame["units"] > 0).groupby([frame["store_id"], frame["item_id"]]).cumsum() > 0
    frame = frame[launched]
    frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
    for name in ("store_id", "item_id", "dept_id", "cat_id", "state_id"):
        frame[name] = frame[name].astype(str)
    frame["units"] = frame["units"].astype(int)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame[COLUMNS].to_csv(out, index=False, float_format="%.2f")
    return len(frame)


def upload(api_url: str, key: str, sales_csv: Path, calibration: Path) -> dict[str, object]:
    """Import sales and calibration through the API, then run a forecast job and wait."""
    import httpx

    headers = {"X-API-Key": key}
    with httpx.Client(base_url=api_url, headers=headers, timeout=600) as client:
        started = time.perf_counter()
        with sales_csv.open("rb") as handle:
            sales = client.post(
                "/api/v1/imports/sales",
                files={"file": (sales_csv.name, handle, "text/csv")},
                data={"missing_day_policy": "zero"},
            )
        sales.raise_for_status()
        import_seconds = time.perf_counter() - started
        dataset = sales.json()["dataset_id"]
        with calibration.open("rb") as handle:
            client.post(
                "/api/v1/imports/calibration",
                files={"file": (calibration.name, handle, "application/json")},
            ).raise_for_status()
        started = time.perf_counter()
        job = client.post(
            "/api/v1/jobs/forecast", json={"dataset_id": dataset, "seed_demo_stock": True}
        )
        job.raise_for_status()
        job_id = job.json()["id"]
        while True:
            state = client.get(f"/api/v1/jobs/{job_id}").json()
            if state["status"] != "running":
                break
            time.sleep(2)
        return {
            "dataset_id": dataset,
            "import_seconds": round(import_seconds, 1),
            "job_seconds": round(time.perf_counter() - started, 1),
            "job": state,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--api-url", help="also upload to this API (key from INVENTRA_API_KEY)")
    parser.add_argument("--calibration", type=Path, help="calibration export to upload")
    args = parser.parse_args()
    rows = convert(args.panel, args.out)
    print(f"wrote {rows:,} rows ({args.out.stat().st_size / 2**20:.1f} MiB) to {args.out}")
    if args.api_url is None:
        return 0
    key = os.environ.get("INVENTRA_API_KEY")
    if not key or args.calibration is None:
        print("error: --api-url needs INVENTRA_API_KEY and --calibration", file=sys.stderr)
        return 1
    print(upload(args.api_url, key, args.out, args.calibration))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
