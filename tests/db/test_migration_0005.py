"""Migration 0005 adds the catalog and supply tables and changes nothing that exists."""

from datetime import date
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, inspect, text

from inventra.db.migrate import downgrade, upgrade
from inventra.db.models import Store
from inventra.db.session import make_engine, session_factory, transaction
from inventra.services import catalog

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "tests" / "ingest" / "fixtures" / "catalog"
NEW_TABLES = {
    "catalog_imports",
    "catalog_items",
    "item_aliases",
    "suppliers",
    "item_suppliers",
    "open_order_lines",
    "stock_counts",
}
EXISTING = ("datasets", "stores", "products", "series", "daily_sales", "series_prices")


def _dump(url: str) -> dict[str, list[tuple[Any, ...]]]:
    engine = create_engine(url)
    with engine.connect() as conn:
        out = {
            table: [tuple(r) for r in conn.execute(text(f"SELECT * FROM {table} ORDER BY 1, 2"))]
            for table in EXISTING
        }
    engine.dispose()
    return out


def _seed_0004(url: str) -> None:
    engine = create_engine(url)
    with engine.begin() as conn:
        for sql in (
            "INSERT INTO datasets (id, source, n_series, first_day, last_day, scope_note, "
            "loaded_at, first_d_num) VALUES ('d', 'src', 1, '2024-03-01', '2024-03-02', 'n', "
            "'2024-03-02 00:00:00', 1)",
            "INSERT INTO stores VALUES ('S1', 'MH')",
            "INSERT INTO products VALUES ('A', 'x', 'y')",
            "INSERT INTO series (id, product_id, store_id, dataset_id, first_day) VALUES "
            "('d:S1:A', 'A', 'S1', 'd', '2024-03-01')",
            "INSERT INTO daily_sales (series_id, day, d_num, units, day_status) VALUES "
            "('d:S1:A', '2024-03-01', 1, 3, 'observed')",
            "INSERT INTO series_prices VALUES ('d:S1:A', '2024-03-01', 2.5)",
        ):
            conn.execute(text(sql))
    engine.dispose()


def test_upgrade_and_downgrade_leave_existing_data_alone(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'm.db'}"
    upgrade(url, "0004")
    _seed_0004(url)
    before = _dump(url)
    upgrade(url, "0005")
    assert set(inspect(create_engine(url)).get_table_names()) >= NEW_TABLES
    assert _dump(url) == before
    factory = session_factory(make_engine(url))
    catalog.save(factory, "items", b"item_id,name\nA,Rice\n", "items.csv")
    catalog.save(factory, "suppliers", (CATALOG / "suppliers.csv").read_bytes(), "s.csv")
    catalog.save(
        factory,
        "stock-counts",
        b"store_id,item_id,on_hand\nS1,A,4\n",
        "c.csv",
        as_of_day=date(2024, 3, 2),
    )
    downgrade(url, "0004")
    assert not NEW_TABLES & set(inspect(create_engine(url)).get_table_names())
    assert _dump(url) == before
    # and up again: empty catalog tables, the same existing data
    upgrade(url, "0005")
    assert _dump(url) == before
    with transaction(factory) as session:
        assert session.get(Store, "S1") is not None
