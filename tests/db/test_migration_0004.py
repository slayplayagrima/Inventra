"""Migration 0004 stores existing sales compactly and its downgrade rebuilds every row."""

from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, text

from inventra.db.migrate import downgrade, upgrade
from inventra.db.session import make_engine, session_factory
from inventra.services.batch import panel_from_db

COLUMNS = "series_id, day, d_num, units, returns_units, day_status, sell_price, snap, event_name"
# Hand-written dense rows at revision 0003: one store, two items, six days.
ROWS = [
    ("d:S1:A", "2024-03-01", 1, None, None, "prelaunch", None, 1, "Holi"),
    ("d:S1:A", "2024-03-02", 2, 3, 0, "observed", 2.0, 0, None),
    ("d:S1:A", "2024-03-03", 3, 0, None, "observed", 2.0, 0, None),
    ("d:S1:A", "2024-03-04", 4, 0, None, "zero_filled", 2.5, 0, None),
    ("d:S1:A", "2024-03-05", 5, None, None, "store_gap", None, 1, None),
    ("d:S1:A", "2024-03-06", 6, 0, 1, "observed", 2.5, 0, None),
    ("d:S1:B", "2024-03-01", 1, 1, None, "observed", 1.0, 1, "Holi"),
    ("d:S1:B", "2024-03-02", 2, 0, None, "observed", 1.0, 0, None),
    ("d:S1:B", "2024-03-03", 3, 0, None, "observed", 1.0, 0, None),
    ("d:S1:B", "2024-03-04", 4, 2.5, None, "observed", 1.0, 0, None),
    ("d:S1:B", "2024-03-05", 5, None, None, "store_gap", 1.0, 1, None),
    ("d:S1:B", "2024-03-06", 6, 0, None, "observed", 1.0, 0, None),
]


def _execute(url: str, *statements: tuple[str, dict[str, Any] | None]) -> None:
    engine = create_engine(url)
    with engine.begin() as conn:
        for sql, params in statements:
            conn.execute(text(sql), params or {})
    engine.dispose()


def _rows(url: str, sql: str) -> list[tuple[Any, ...]]:
    engine = create_engine(url)
    with engine.connect() as conn:
        rows = [tuple(r) for r in conn.execute(text(sql)).all()]
    engine.dispose()
    return rows


def _seed_0003(url: str) -> None:
    _execute(
        url,
        (
            "INSERT INTO datasets (id, source, n_series, first_day, last_day, scope_note, "
            "loaded_at) VALUES ('d', 'src', 2, '2024-03-01', '2024-03-06', 'n', "
            "'2024-03-06 00:00:00')",
            None,
        ),
        ("INSERT INTO stores VALUES ('S1', 'MH')", None),
        ("INSERT INTO products VALUES ('A', 'x', 'y'), ('B', 'x', 'y')", None),
        (
            "INSERT INTO series (id, product_id, store_id, dataset_id) VALUES "
            "('d:S1:A', 'A', 'S1', 'd'), ('d:S1:B', 'B', 'S1', 'd')",
            None,
        ),
        *[
            (
                f"INSERT INTO daily_sales ({COLUMNS}) VALUES "
                "(:s, :day, :n, :u, :r, :st, :p, :snap, :e)",
                dict(zip(("s", "day", "n", "u", "r", "st", "p", "snap", "e"), row, strict=True)),
            )
            for row in ROWS
        ],
    )


def test_upgrade_leaves_out_implied_rows_and_reads_back_the_same(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'm.db'}"
    upgrade(url, "0003")
    _seed_0003(url)
    upgrade(url, "0004")
    # left out: A's pre-launch day and B's observed zeros on 03-02, 03-03 and 03-06, plus A's
    # observed zero on 03-03 (implied status "observed"); kept: sales, missing days, returns and
    # the zero_filled zero
    stored = _rows(url, "SELECT series_id, day FROM daily_sales ORDER BY series_id, day")
    assert stored == [
        ("d:S1:A", "2024-03-02"),
        ("d:S1:A", "2024-03-04"),
        ("d:S1:A", "2024-03-05"),
        ("d:S1:A", "2024-03-06"),
        ("d:S1:B", "2024-03-01"),
        ("d:S1:B", "2024-03-04"),
        ("d:S1:B", "2024-03-05"),
    ]
    assert _rows(url, "SELECT implicit_zero_status, first_d_num FROM datasets") == [("observed", 1)]
    assert _rows(url, "SELECT id, first_day FROM series ORDER BY id") == [
        ("d:S1:A", "2024-03-02"),
        ("d:S1:B", "2024-03-01"),
    ]
    assert _rows(url, "SELECT series_id, from_day, price FROM series_prices ORDER BY 1, 2") == [
        ("d:S1:A", "2024-03-01", None),
        ("d:S1:A", "2024-03-02", 2.0),
        ("d:S1:A", "2024-03-04", 2.5),
        ("d:S1:A", "2024-03-05", None),
        ("d:S1:A", "2024-03-06", 2.5),
        ("d:S1:B", "2024-03-01", 1.0),
    ]
    assert _rows(url, "SELECT day, snap, event_name FROM calendar_days ORDER BY day")[:2] == [
        ("2024-03-01", 1, "Holi"),
        ("2024-03-02", 0, None),
    ]
    with session_factory(make_engine(url))() as session:
        panel = panel_from_db(session, "d")
    expected = sorted(ROWS)
    assert list(panel["id"]) == [r[0] for r in expected]
    assert list(panel["day_status"]) == [r[5] for r in expected]
    assert [None if u != u else u for u in panel["sales"]] == [r[3] for r in expected]
    assert list(panel["snap"]) == [r[7] for r in expected]


def test_downgrade_rebuilds_every_dense_row(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'm.db'}"
    upgrade(url, "0003")
    _seed_0003(url)
    before = _rows(url, f"SELECT {COLUMNS} FROM daily_sales ORDER BY series_id, day")
    upgrade(url, "0004")
    downgrade(url, "0003")
    after = _rows(url, f"SELECT {COLUMNS} FROM daily_sales ORDER BY series_id, day")
    assert after == before
    assert _rows(url, "SELECT version_num FROM alembic_version") == [("0003",)]
