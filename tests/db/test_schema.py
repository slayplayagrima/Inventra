"""Tests for migrations and the immutability of runs and their outputs."""

from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import inspect

from inventra.db.migrate import downgrade, upgrade
from inventra.db.models import Base, Dataset, ImmutableRecordError, ModelRun
from inventra.db.session import make_engine, session_factory, transaction


def _url(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'test.db'}"


def test_migration_matches_the_orm_schema(tmp_path: Path) -> None:
    """After 'upgrade head' the database has exactly the ORM's tables and columns."""
    url = _url(tmp_path)
    upgrade(url)
    engine = make_engine(url)
    with engine.connect() as connection:
        diff = compare_metadata(MigrationContext.configure(connection), Base.metadata)
    assert diff == []
    tables = set(inspect(engine).get_table_names()) - {"alembic_version"}
    assert tables == set(Base.metadata.tables)


def test_downgrade_removes_everything(tmp_path: Path) -> None:
    """Downgrading to base leaves only Alembic's own version table."""
    url = _url(tmp_path)
    upgrade(url)
    downgrade(url)
    assert set(inspect(make_engine(url)).get_table_names()) <= {"alembic_version"}


def _run(run_id: str = "r1") -> ModelRun:
    now = datetime.now(UTC)
    return ModelRun(
        id=run_id,
        kind="forecast",
        status="succeeded",
        model="kalman_ll_s7",
        dataset_id="d",
        code_version="test",
        config={},
        metrics={},
        started_at=now,
        finished_at=now,
    )


def test_runs_cannot_be_modified_or_deleted(tmp_path: Path) -> None:
    """Once written, a model run refuses updates and deletes."""
    url = _url(tmp_path)
    upgrade(url)
    factory = session_factory(make_engine(url))
    with transaction(factory) as session:
        session.add(
            Dataset(
                id="d",
                source="s",
                n_series=1,
                first_day=date(2011, 1, 29),
                last_day=date(2011, 2, 1),
                scope_note="n",
                loaded_at=datetime.now(UTC),
            )
        )
        session.flush()
        session.add(_run())
    with pytest.raises(ImmutableRecordError), transaction(factory) as session:
        run = session.get(ModelRun, "r1")
        assert run is not None
        run.status = "failed"
    with pytest.raises(ImmutableRecordError), transaction(factory) as session:
        session.delete(session.get(ModelRun, "r1"))
    with factory() as session:
        run = session.get(ModelRun, "r1")
        assert run is not None and run.status == "succeeded"


def test_foreign_keys_are_enforced(tmp_path: Path) -> None:
    """SQLite foreign keys are on: a run cannot reference a missing dataset."""
    url = _url(tmp_path)
    upgrade(url)
    factory = session_factory(make_engine(url))
    with pytest.raises(Exception, match="FOREIGN KEY"), transaction(factory) as session:
        session.add(_run("orphan"))
