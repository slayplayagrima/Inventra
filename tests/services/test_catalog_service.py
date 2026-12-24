"""Storing catalog and supply files: upserts, append-only records, audit rows and read-back."""

from datetime import date
from pathlib import Path

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from inventra.db.migrate import upgrade
from inventra.db.models import (
    CatalogImport,
    CatalogItem,
    ImmutableRecordError,
    StockCount,
    Store,
)
from inventra.db.session import make_engine, session_factory, transaction
from inventra.ingest import ImportRejectedError, import_sales
from inventra.ingest.catalog import file_sha256
from inventra.services import catalog

ROOT = Path(__file__).resolve().parents[2]
RETAIL = ROOT / "tests" / "fixtures" / "online_retail_ii"
CATALOG = ROOT / "tests" / "ingest" / "fixtures" / "catalog"
ITEM_MAPPING = {"item_id": "StockCode", "name": "Description"}


@pytest.fixture
def factory(tmp_path: Path) -> sessionmaker[Session]:
    url = f"sqlite:///{tmp_path / 'catalog.db'}"
    upgrade(url)
    made = session_factory(make_engine(url))
    with transaction(made) as session:
        session.add(Store(id="UK_ONLINE", state="UK"))
    return made


def _load_all(factory: sessionmaker[Session]) -> None:
    catalog.save(
        factory,
        "items",
        (RETAIL / "items.csv").read_bytes(),
        "items.csv",
        column_mapping=ITEM_MAPPING,
    )
    for kind, name in (
        ("suppliers", "suppliers.csv"),
        ("supplier-items", "supplier_items.csv"),
        ("item-aliases", "item_aliases.csv"),
    ):
        catalog.save(factory, kind, (CATALOG / name).read_bytes(), name)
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
        as_of_day=date(2011, 8, 30),
    )


def test_master_data_is_upserted_and_every_file_is_recorded(
    factory: sessionmaker[Session],
) -> None:
    raw = (RETAIL / "items.csv").read_bytes()
    _, first = catalog.save(factory, "items", raw, "items.csv", column_mapping=ITEM_MAPPING)
    assert (first["n_inserted"], first["n_updated"], first["n_unchanged"]) == (6, 0, 0)
    _, again = catalog.save(factory, "items", raw, "items.csv", column_mapping=ITEM_MAPPING)
    assert (again["n_inserted"], again["n_updated"], again["n_unchanged"]) == (0, 0, 6)
    renamed = b"StockCode,Description\n20725,LUNCH BAG RED\nNEW1,New item\n"
    import_id, changed = catalog.save(
        factory, "items", renamed, "fix.csv", column_mapping=ITEM_MAPPING
    )
    assert (changed["n_inserted"], changed["n_updated"], changed["n_unchanged"]) == (1, 1, 0)
    with factory() as session:
        item = session.get(CatalogItem, "20725")
        assert item is not None and item.name == "LUNCH BAG RED"
        assert item.import_id == import_id
        untouched = session.get(CatalogItem, "21212")
        assert untouched is not None and untouched.import_id != import_id
        imports = session.scalars(select(CatalogImport).order_by(CatalogImport.created_at)).all()
        assert [i.n_rows for i in imports] == [6, 6, 2]
        assert imports[-1].report["n_updated"] == 1
        assert imports[-1].content_sha256 == file_sha256(renamed)


def test_a_refused_file_writes_nothing(factory: sessionmaker[Session]) -> None:
    with pytest.raises(ImportRejectedError, match="import the item first"):
        catalog.save(factory, "stock-counts", b"store_id,item_id,on_hand\nUK_ONLINE,X,1\n", "c")
    with factory() as session:
        assert session.scalar(select(func.count()).select_from(CatalogImport)) == 0


def test_counts_and_order_snapshots_are_append_only(factory: sessionmaker[Session]) -> None:
    _load_all(factory)
    with factory() as session:
        count = session.scalars(select(StockCount)).first()
        assert count is not None
        count.on_hand = 0
        with pytest.raises(ImmutableRecordError):
            session.commit()


def test_an_item_reads_back_with_terms_orders_and_latest_counts(
    factory: sessionmaker[Session],
) -> None:
    _load_all(factory)
    # a newer snapshot replaces the open orders; an older one changes nothing
    catalog.save(
        factory,
        "open-orders",
        b"order_ref,supplier_id,store_id,item_id,qty_ordered\nPO-1003,SUP_A,UK_ONLINE,20725,20\n",
        "newer.csv",
        as_of_day=date(2011, 9, 1),
    )
    catalog.save(
        factory,
        "open-orders",
        b"order_ref,supplier_id,store_id,item_id,qty_ordered\nPO-0001,SUP_A,UK_ONLINE,20725,9\n",
        "older.csv",
        as_of_day=date(2011, 8, 1),
    )
    with factory() as session:
        detail = catalog.item_detail(session, "20725")
        assert catalog.item_detail(session, "NOPE") is None
    assert detail is not None
    assert [a["alias_code"] for a in detail["aliases"]] == ["20725A", "LB-RED"]
    preferred, other = detail["suppliers"]
    assert (preferred["supplier_id"], preferred["preferred"]) == ("SUP_A", True)
    assert preferred["effective_lead_time_days"] == 5  # the supplier default
    assert other["effective_lead_time_days"] == 7  # the item override
    assert detail["open_orders"]["as_of_day"] == "2011-09-01"
    assert [o["order_ref"] for o in detail["open_orders"]["lines"]] == ["PO-1003"]
    assert detail["stock_counts"] == [
        {"store_id": "UK_ONLINE", "counted_on": "2011-08-30", "on_hand": 35.0, "note": None}
    ]


def test_the_preview_checks_rows_against_the_stored_catalog(
    factory: sessionmaker[Session],
) -> None:
    with factory() as session:
        before = catalog.preview(
            session, "supplier-items", (CATALOG / "supplier_items.csv").read_bytes()
        )
    assert before["errors"][0]["message"].startswith("unknown item_id")
    assert before["suggested_mapping"]["pack_size"] == "pack_size"
    _load_all(factory)
    with factory() as session:
        after = catalog.preview(
            session, "items", (RETAIL / "items.csv").read_bytes(), column_mapping=ITEM_MAPPING
        )
        assert after["errors"] == [] and len(after["sample"]) == 6
        suggestion = catalog.preview(session, "items", (RETAIL / "items.csv").read_bytes())
    # Description is suggested as the name; StockCode as the item
    assert suggestion["suggested_mapping"] == ITEM_MAPPING


def test_sales_keep_their_history_through_item_aliases(factory: sessionmaker[Session]) -> None:
    _load_all(factory)
    lines = (RETAIL / "lines.csv").read_text()
    # the first 300 lines of 20725 use its old code, as a relabelled product would
    head, *body = lines.splitlines(keepends=True)
    renamed, seen = [], 0
    for line in body:
        if ",20725," in line and seen < 300:
            line, seen = line.replace(",20725,", ",20725A,"), seen + 1
        renamed.append(line)
    raw = (head + "".join(renamed)).encode()
    args = {
        "missing_day_policy": "zero",
        "format": "lines",
        "timezone": "Europe/London",
        "closed_weekdays": "SAT",
        "column_mapping": {
            "item_id": "StockCode",
            "units": "Quantity",
            "timestamp": "InvoiceDate",
            "sell_price": "Price",
            "bill_id": "Invoice",
        },
    }
    original = import_sales(lines.encode(), **args)  # type: ignore[arg-type]
    split = import_sales(raw, **args)  # type: ignore[arg-type]
    with factory() as session:
        aliases = catalog.item_aliases(session)
    merged = import_sales(raw, item_aliases=aliases, **args)  # type: ignore[arg-type]
    assert split.panel["item_id"].nunique() == 7  # the old code is a separate series
    assert merged.panel["item_id"].nunique() == 6
    assert merged.gap_report["item_aliases"]["rows_rewritten"] == 300
    columns = ["item_id", "date", "sales", "returns_units", "day_status"]
    left = original.panel[columns].reset_index(drop=True)
    right = merged.panel[columns].reset_index(drop=True)
    assert left.equals(right)
    assert merged.dataset_id != original.dataset_id  # the applied alias joins the id
    unused = import_sales(lines.encode(), item_aliases=aliases, **args)  # type: ignore[arg-type]
    assert unused.dataset_id == original.dataset_id  # no alias matched: same id
