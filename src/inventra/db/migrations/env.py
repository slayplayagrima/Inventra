"""Alembic environment: migrates the database named by the URL in the Alembic config,
falling back to `Settings().database_url` (INVENTRA_DATABASE_URL)."""

from alembic import context
from sqlalchemy import create_engine

from inventra.config import Settings
from inventra.db.models import Base

config = context.config
url = config.get_main_option("sqlalchemy.url") or Settings().database_url


def run_migrations_offline() -> None:
    """Emit SQL without a live connection."""
    context.configure(
        url=url, target_metadata=Base.metadata, literal_binds=True, render_as_batch=True
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Apply migrations over a live connection."""
    # Plain engine: SQLite table rebuilds (batch mode) need foreign-key enforcement off during
    # migrations, as Alembic recommends. The application engine keeps it on.
    engine = create_engine(url)
    with engine.connect() as connection:
        context.configure(
            connection=connection, target_metadata=Base.metadata, render_as_batch=True
        )
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
