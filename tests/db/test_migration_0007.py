"""Migration 0007 adds windows and kinds to calibration entries, modes and stock checks to
recommendations and min/max to items, and keeps every existing row."""

from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, inspect, text

from inventra.db.migrate import downgrade, upgrade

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
    "INSERT INTO catalog_imports (id, kind, file_name, content_sha256, n_rows, report, "
    "created_at) VALUES ('i', 'items', 'items.csv', 'x', 1, '{}', '2024-03-02 00:00:00')",
    "INSERT INTO catalog_items (item_id, name, unit, status, import_id, updated_at) VALUES "
    "('A', 'a', 'piece', 'active', 'i', '2024-03-02 00:00:00')",
)
TABLES = ("calibration_entries", "recommendations", "catalog_items")
NEW = {
    "calibration_entries": {"window_days", "kind", "n_origins"},
    "recommendations": {"mode", "stock_check"},
    "catalog_items": {"min_stock", "max_stock"},
}


def _seeded(tmp_path: Path) -> str:
    url = f"sqlite:///{tmp_path / 'm.db'}"
    upgrade(url, "0006")
    engine = create_engine(url)
    with engine.begin() as conn:
        for sql in SEED:
            conn.execute(text(sql))
    engine.dispose()
    return url


def _rows(url: str, columns: dict[str, str]) -> dict[str, list[tuple[Any, ...]]]:
    engine = create_engine(url)
    with engine.connect() as conn:
        out = {
            t: [tuple(r) for r in conn.execute(text(f"SELECT {c} FROM {t}"))]
            for t, c in columns.items()
        }
    engine.dispose()
    return out


OLD = {
    "calibration_entries": "id, lead_time_days, review_days, error_quantile, status",
    "recommendations": "model_run_id, series_id, calibration_entry_id, order_quantity, breakdown",
    "catalog_items": "item_id, name, unit",
}


def _columns(url: str, table: str) -> set[str]:
    engine = create_engine(url)
    names = {c["name"] for c in inspect(engine).get_columns(table)}
    engine.dispose()
    return names


def test_upgrade_fills_windows_and_downgrade_restores_the_old_shape(tmp_path: Path) -> None:
    url = _seeded(tmp_path)
    before = _rows(url, OLD)
    upgrade(url, "0007")
    for table, columns in NEW.items():
        assert _columns(url, table) >= columns
    assert _rows(url, OLD) == before
    added = _rows(
        url,
        {
            "calibration_entries": "window_days, kind, n_origins",
            "recommendations": "mode, stock_check",
            "catalog_items": "min_stock, max_stock",
        },
    )
    assert added == {
        "calibration_entries": [(9, "anchor", None)],
        "recommendations": [(None, None)],
        "catalog_items": [(None, None)],
    }
    downgrade(url, "0006")
    for table, columns in NEW.items():
        assert not columns & _columns(url, table)
    assert _rows(url, OLD) == before


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            "UPDATE calibration_entries SET kind = 'interpolated'",
            "calibration entries are interpolated",
        ),
        ("UPDATE recommendations SET mode = 'M1'", "recommendations have a mode"),
        ("UPDATE recommendations SET calibration_entry_id = NULL", "have no calibration entry"),
        ("UPDATE model_runs SET kind = 'validation' WHERE id = 'c'", "validation or monitoring"),
        ("UPDATE catalog_items SET max_stock = 5", "items have a min or max stock"),
    ],
)
def test_downgrade_is_refused_while_new_values_exist(
    tmp_path: Path, change: str, message: str
) -> None:
    url = _seeded(tmp_path)
    upgrade(url, "0007")
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text(change))
    engine.dispose()
    with pytest.raises(RuntimeError, match=message):
        downgrade(url, "0006")
    assert "mode" in _columns(url, "recommendations")
