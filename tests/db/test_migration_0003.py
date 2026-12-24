"""Migration 0003 keeps existing sales, adds units and returns, and only downgrades safely."""

from pathlib import Path

import pytest
from sqlalchemy import create_engine, text

from inventra.db.migrate import downgrade, upgrade


def _seed_0002(url: str) -> None:
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO datasets (id, source, n_series, first_day, last_day, scope_note, "
                "loaded_at) VALUES ('d', 'src', 1, '2024-03-01', '2024-03-02', 'n', "
                "'2024-03-02 00:00:00')"
            )
        )
        conn.execute(text("INSERT INTO stores VALUES ('S1', '-')"))
        conn.execute(text("INSERT INTO products VALUES ('A', 'x', 'y')"))
        conn.execute(text("INSERT INTO series VALUES ('d:S1:A', 'A', 'S1', 'd')"))
        conn.execute(
            text(
                "INSERT INTO daily_sales (series_id, day, d_num, units, snap, day_status) VALUES "
                "('d:S1:A', '2024-03-01', 1, 3, 0, 'observed'), "
                "('d:S1:A', '2024-03-02', 2, NULL, 0, 'store_gap')"
            )
        )
    engine.dispose()


def _scalar(url: str, sql: str) -> object:
    engine = create_engine(url)
    with engine.connect() as conn:
        value = conn.execute(text(sql)).scalar_one()
    engine.dispose()
    return value


def test_upgrade_keeps_sales_and_defaults_the_unit(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'm.db'}"
    upgrade(url, "0002")
    _seed_0002(url)
    upgrade(url, "0003")
    assert _scalar(url, "SELECT units FROM daily_sales WHERE d_num = 1") == 3
    assert _scalar(url, "SELECT COUNT(*) FROM daily_sales WHERE units IS NULL") == 1
    assert _scalar(url, "SELECT COUNT(*) FROM daily_sales WHERE returns_units IS NULL") == 2
    assert _scalar(url, "SELECT unit FROM series") == "piece"
    assert _scalar(url, "SELECT import_format FROM datasets") is None


def test_downgrade_is_refused_while_units_are_fractional(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'm.db'}"
    upgrade(url, "0002")
    _seed_0002(url)
    upgrade(url, "0003")
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text("UPDATE daily_sales SET units = 1.25 WHERE d_num = 1"))
    engine.dispose()
    with pytest.raises(RuntimeError, match="fractional units"):
        downgrade(url, "0002")
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text("UPDATE daily_sales SET units = 2 WHERE d_num = 1"))
    engine.dispose()
    downgrade(url, "0002")
    assert _scalar(url, "SELECT units FROM daily_sales WHERE d_num = 1") == 2
    assert _scalar(url, "SELECT version_num FROM alembic_version") == "0002"
