"""Migration 0002 converts stored service levels to basis points exactly, and back."""

from pathlib import Path

from sqlalchemy import create_engine, text

from inventra.db.migrate import downgrade, upgrade

LEVELS = (0.8, 0.9, 0.95, 0.98)


def _seed_0001(url: str) -> None:
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO datasets VALUES ('d', 'src', 0, '2016-01-01', '2016-01-02', 'n', "
                "'2016-01-02 00:00:00')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO model_runs (id, kind, status, model, dataset_id, code_version, config,"
                " metrics, started_at, finished_at) VALUES ('r', 'calibration', 'succeeded', 'm',"
                " 'd', 'v', '{}', '{}', '2016-01-02 00:00:00', '2016-01-02 00:00:00')"
            )
        )
        for level in LEVELS:
            conn.execute(
                text(
                    "INSERT INTO calibration_entries (model_run_id, model, segment, lead_time_days,"
                    " review_days, service_level, error_quantile, status, n_calibration_windows)"
                    " VALUES ('r', 'm', 'all', 7, 7, :level, 1.0, 'validated', 1)"
                ),
                {"level": level},
            )
    engine.dispose()


def test_upgrade_converts_to_basis_points_and_downgrade_restores(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'm.db'}"
    upgrade(url, "0001")
    _seed_0001(url)
    upgrade(url)
    engine = create_engine(url)
    with engine.connect() as conn:
        bp = sorted(
            r[0] for r in conn.execute(text("SELECT service_level_bp FROM calibration_entries"))
        )
        units_nullable = conn.execute(
            text("SELECT \"notnull\" FROM pragma_table_info('daily_sales') WHERE name = 'units'")
        ).scalar_one()
        origin = conn.execute(text("SELECT origin FROM datasets")).scalar_one()
    engine.dispose()
    assert bp == [8000, 9000, 9500, 9800]
    assert units_nullable == 0 and origin == "benchmark"
    downgrade(url, "0001")
    engine = create_engine(url)
    with engine.connect() as conn:
        levels = sorted(
            r[0] for r in conn.execute(text("SELECT service_level FROM calibration_entries"))
        )
    engine.dispose()
    assert levels == list(LEVELS)
