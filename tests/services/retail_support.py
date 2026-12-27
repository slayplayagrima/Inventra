"""Shared setup for the service tests on the real Online Retail II extract.

Sales are the real extract (closed on Saturdays, cancellations on bills starting with "C"). The
catalog, supplier terms, open orders and counts are the hand-written fixtures in
tests/ingest/fixtures/catalog (test values, not real supplier terms).
"""

import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session, sessionmaker

from inventra.db.migrate import upgrade
from inventra.db.session import make_engine, session_factory
from inventra.ingest import import_sales
from inventra.services import batch, catalog

ROOT = Path(__file__).resolve().parents[2]
RETAIL = ROOT / "tests" / "fixtures" / "online_retail_ii"
CATALOG = ROOT / "tests" / "ingest" / "fixtures" / "catalog"
SALES_ARGS: dict[str, Any] = {
    "missing_day_policy": "zero",
    "format": "lines",
    "timezone": "Europe/London",
    "closed_weekdays": "SAT",
    "return_bill_prefix": "C",
    "column_mapping": {
        "item_id": "StockCode",
        "units": "Quantity",
        "timestamp": "InvoiceDate",
        "sell_price": "Price",
        "bill_id": "Invoice",
    },
}


def database(path: Path) -> sessionmaker[Session]:
    """A migrated SQLite database at `path`."""
    url = f"sqlite:///{path}"
    upgrade(url)
    return session_factory(make_engine(url))


def load_sales(factory: sessionmaker[Session], until: str | None = None) -> str:
    """Import the extract's bill lines (those before `until` when given); the dataset id."""
    raw = (RETAIL / "lines.csv").read_bytes()
    if until is not None:
        frame = pd.read_csv(RETAIL / "lines.csv", dtype=str, keep_default_na=False)
        raw = frame[frame["InvoiceDate"] < until].to_csv(index=False).encode()
    result = import_sales(raw, **SALES_ARGS)
    batch.load_dataset(
        factory,
        result.panel,
        result.dataset_id,
        "retail",
        origin="import",
        metadata=result.metadata,
    )
    return result.dataset_id


def load_catalog(factory: sessionmaker[Session], items: bytes | None = None) -> None:
    """Items (with `items` replacing the extract's own file when given), suppliers, terms,
    open orders and counts from the fixtures."""
    mapping = {"item_id": "StockCode", "name": "Description"}
    if items is None:
        catalog.save(
            factory,
            "items",
            (RETAIL / "items.csv").read_bytes(),
            "items.csv",
            column_mapping=mapping,
        )
    else:
        catalog.save(factory, "items", items, "items.csv")
    catalog.save(factory, "suppliers", (CATALOG / "suppliers.csv").read_bytes(), "suppliers.csv")
    catalog.save(
        factory,
        "supplier-items",
        (CATALOG / "supplier_items.csv").read_bytes(),
        "supplier_items.csv",
    )
    catalog.save(
        factory,
        "open-orders",
        (CATALOG / "open_orders.csv").read_bytes(),
        "open_orders.csv",
        as_of_day=date(2011, 8, 30),
    )
    catalog.save(
        factory,
        "stock-counts",
        (CATALOG / "stock_counts.csv").read_bytes(),
        "stock_counts.csv",
        as_of_day=date(2011, 8, 25),
    )


def calibration(
    dataset_hash: str = "benchmark0000", status: str | None = None, windows: range | None = None
) -> bytes:
    """A hand-written format-2 calibration export (W from 7 to 21 by default, R = 7).

    Statuses: 0.90 validated except smooth, 0.95 not validated (or `status` everywhere).
    """
    entries = []
    for segment in ("smooth", "erratic", "intermittent", "lumpy", "all"):
        for window in windows or range(7, 22):
            for alpha in (0.9, 0.95):
                state = status or (
                    "validated" if alpha == 0.9 and segment != "smooth" else "not_validated"
                )
                entries.append(
                    {
                        "model": "kalman_ll_s7",
                        "segment": segment,
                        "lead_time_days": window - 7,
                        "review_days": 7,
                        "window_days": window,
                        "kind": "anchor" if window % 7 == 0 else "interpolated",
                        "service_level": alpha,
                        "error_quantile": 0.5 + alpha + window / 100,
                        "status": state,
                        "n_calibration_windows": 100,
                        "n_origins": 10,
                    }
                )
    payload = {"format_version": 2, "dataset_hash": dataset_hash, "entries": entries}
    return json.dumps(payload).encode()
