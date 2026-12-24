"""sales ingestion v2: fractional units, returns, per-series unit, import format and options

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-23
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Apply this revision. Existing whole-number units are kept as they are."""
    with op.batch_alter_table("datasets") as batch:
        batch.add_column(sa.Column("import_format", sa.String(20), nullable=True))
        batch.add_column(sa.Column("import_options", sa.JSON(), nullable=True))

    with op.batch_alter_table("series") as batch:
        batch.add_column(sa.Column("unit", sa.String(10), server_default="piece", nullable=False))

    with op.batch_alter_table("daily_sales") as batch:
        batch.alter_column(
            "units", existing_type=sa.Integer(), type_=sa.Float(), existing_nullable=True
        )
        batch.add_column(sa.Column("returns_units", sa.Float(), nullable=True))


def downgrade() -> None:
    """Revert this revision; refused while any stored units are fractional (kg or l items)."""
    fractional = (
        op.get_bind()
        .execute(
            sa.text(
                "SELECT COUNT(*) FROM daily_sales "
                "WHERE units IS NOT NULL AND units <> CAST(units AS INTEGER)"
            )
        )
        .scalar_one()
    )
    if fractional:
        raise RuntimeError(f"cannot downgrade: {fractional} daily_sales rows have fractional units")
    with op.batch_alter_table("daily_sales") as batch:
        batch.drop_column("returns_units")
        batch.alter_column(
            "units", existing_type=sa.Float(), type_=sa.Integer(), existing_nullable=True
        )

    with op.batch_alter_table("series") as batch:
        batch.drop_column("unit")

    with op.batch_alter_table("datasets") as batch:
        batch.drop_column("import_options")
        batch.drop_column("import_format")
