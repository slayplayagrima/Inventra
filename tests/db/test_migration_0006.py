"""Migration 0006 adds the supply-planner columns to recommendations and keeps every line."""

from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, inspect, text

from inventra.db.migrate import downgrade, upgrade

NEW_COLUMNS = {
    "planner",
    "supplier_id",
    "moq",
    "unit_cost",
    "order_value",
    "stock_count_id",
    "open_orders_import_id",
}
SEED = (
    "INSERT INTO datasets (id, source, n_series, first_day, last_day, scope_note, loaded_at, "
    "first_d_num) VALUES ('d', 'src', 1, '2024-03-01', '2024-03-02', 'n', "
    "'2024-03-02 00:00:00', 1)",
    "INSERT INTO stores VALUES ('S1', 'MH')",
    "INSERT INTO products VALUES ('A', 'x', 'y')",
    "INSERT INTO series (id, product_id, store_id, dataset_id, first_day) VALUES "
    "('d:S1:A', 'A', 'S1', 'd', '2024-03-01')",
    "INSERT INTO model_runs (id, kind, status, model, dataset_id, code_version, config, metrics, "
    "started_at, finished_at) VALUES ('r', 'recommendation', 'succeeded', 'm', 'd', 'v', '{}', "
    "'{}', '2024-03-02 00:00:00', '2024-03-02 00:00:00')",
    "INSERT INTO model_runs (id, kind, status, model, dataset_id, code_version, config, metrics, "
    "started_at, finished_at) VALUES ('c', 'calibration', 'succeeded', 'm', 'd', 'v', '{}', '{}', "
    "'2024-03-02 00:00:00', '2024-03-02 00:00:00')",
    "INSERT INTO calibration_entries (id, model_run_id, model, segment, lead_time_days, "
    "review_days, service_level_bp, error_quantile, status, n_calibration_windows) VALUES "
    "(1, 'c', 'm', 'all', 2, 7, 9000, 1.4, 'validated', 10)",
    "INSERT INTO inventory_snapshots (id, series_id, on_hand, on_order, source, as_of_day, note, "
    "created_at) VALUES (1, 'd:S1:A', 4, 0, 'import', '2024-03-02', '', '2024-03-02 00:00:00')",
    "INSERT INTO recommendations (model_run_id, series_id, lead_time_days, service_level_bp, "
    "inventory_snapshot_id, calibration_entry_id, review_days, case_pack, segment, "
    "calibration_status, expected_demand_lead_time, expected_demand_protection_window, "
    "safety_stock, order_up_to_level, inventory_position, order_quantity_raw, order_quantity, "
    "days_of_cover, breakdown) VALUES ('r', 'd:S1:A', 2, 9000, 1, 1, 7, 1, 'all', 'validated', "
    "2.0, 9.0, 4.2, 13.2, 4.0, 9.2, 10.0, 2.0, '{}')",
)


def _lines(url: str) -> list[tuple[Any, ...]]:
    engine = create_engine(url)
    with engine.connect() as conn:
        rows = [
            tuple(r)
            for r in conn.execute(
                text(
                    "SELECT model_run_id, series_id, lead_time_days, service_level_bp, "
                    "inventory_snapshot_id, order_quantity, breakdown FROM recommendations"
                )
            )
        ]
    engine.dispose()
    return rows


def _columns(url: str) -> set[str]:
    engine = create_engine(url)
    columns = {c["name"] for c in inspect(engine).get_columns("recommendations")}
    engine.dispose()
    return columns


def test_upgrade_keeps_grid_lines_and_downgrade_restores_the_old_shape(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'm.db'}"
    upgrade(url, "0005")
    engine = create_engine(url)
    with engine.begin() as conn:
        for sql in SEED:
            conn.execute(text(sql))
    engine.dispose()
    before = _lines(url)
    upgrade(url, "0006")
    assert _columns(url) >= NEW_COLUMNS
    assert _lines(url) == before
    engine = create_engine(url)
    with engine.connect() as conn:
        assert conn.execute(text("SELECT planner FROM recommendations")).scalar_one() == "grid"
    engine.dispose()
    downgrade(url, "0005")
    assert not NEW_COLUMNS & _columns(url)
    assert _lines(url) == before


def test_downgrade_is_refused_while_supply_lines_exist(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'm.db'}"
    upgrade(url, "0005")
    engine = create_engine(url)
    with engine.begin() as conn:
        for sql in SEED:
            conn.execute(text(sql))
    engine.dispose()
    upgrade(url, "0006")
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE recommendations SET planner = 'supply', inventory_snapshot_id = NULL")
        )
    engine.dispose()
    with pytest.raises(RuntimeError, match="1 recommendations come from the supply planner"):
        downgrade(url, "0005")
    assert "planner" in _columns(url)
