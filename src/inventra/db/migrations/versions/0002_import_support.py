"""import support: day status, nullable units, dataset import metadata, service-level basis points

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-04
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Apply this revision, converting existing service levels to basis points."""
    with op.batch_alter_table("datasets") as batch:
        batch.alter_column("first_day", existing_type=sa.Date(), nullable=True)
        batch.alter_column("last_day", existing_type=sa.Date(), nullable=True)
        batch.add_column(
            sa.Column("origin", sa.String(30), server_default="benchmark", nullable=False)
        )
        batch.add_column(sa.Column("missing_day_policy", sa.String(20), nullable=True))
        batch.add_column(sa.Column("closure_day_allowance", sa.Integer(), nullable=True))
        batch.add_column(sa.Column("max_missing_share", sa.Float(), nullable=True))
        batch.add_column(sa.Column("column_mapping", sa.JSON(), nullable=True))
        batch.add_column(sa.Column("gap_report", sa.JSON(), nullable=True))
        batch.add_column(sa.Column("content_sha256", sa.String(64), nullable=True))

    with op.batch_alter_table("daily_sales") as batch:
        batch.alter_column("units", existing_type=sa.Integer(), nullable=True)
        batch.add_column(
            sa.Column("day_status", sa.String(20), server_default="observed", nullable=False)
        )

    with op.batch_alter_table("calibration_entries") as batch:
        batch.add_column(sa.Column("service_level_bp", sa.Integer(), nullable=True))
    op.execute(
        "UPDATE calibration_entries "
        "SET service_level_bp = CAST(ROUND(service_level * 10000) AS INTEGER)"
    )
    with op.batch_alter_table("calibration_entries", recreate="always") as batch:
        batch.alter_column("service_level_bp", existing_type=sa.Integer(), nullable=False)
        batch.drop_column("service_level")
        batch.create_unique_constraint(
            "uq_calibration_entry",
            ["model_run_id", "model", "segment", "lead_time_days", "service_level_bp"],
        )

    with op.batch_alter_table("recommendations") as batch:
        batch.add_column(sa.Column("service_level_bp", sa.Integer(), nullable=True))
    op.execute(
        "UPDATE recommendations "
        "SET service_level_bp = CAST(ROUND(service_level * 10000) AS INTEGER)"
    )
    with op.batch_alter_table("recommendations", recreate="always") as batch:
        batch.alter_column("service_level_bp", existing_type=sa.Integer(), nullable=False)
        batch.drop_column("service_level")
        batch.create_primary_key(
            "pk_recommendations",
            ["model_run_id", "series_id", "lead_time_days", "service_level_bp"],
        )


def downgrade() -> None:
    """Revert this revision, converting basis points back to fractions."""
    with op.batch_alter_table("recommendations") as batch:
        batch.add_column(sa.Column("service_level", sa.Float(), nullable=True))
    op.execute("UPDATE recommendations SET service_level = service_level_bp / 10000.0")
    with op.batch_alter_table("recommendations", recreate="always") as batch:
        batch.alter_column("service_level", existing_type=sa.Float(), nullable=False)
        batch.drop_column("service_level_bp")
        batch.create_primary_key(
            "pk_recommendations", ["model_run_id", "series_id", "lead_time_days", "service_level"]
        )

    with op.batch_alter_table("calibration_entries") as batch:
        batch.add_column(sa.Column("service_level", sa.Float(), nullable=True))
    op.execute("UPDATE calibration_entries SET service_level = service_level_bp / 10000.0")
    with op.batch_alter_table("calibration_entries", recreate="always") as batch:
        batch.alter_column("service_level", existing_type=sa.Float(), nullable=False)
        batch.drop_constraint("uq_calibration_entry", type_="unique")
        batch.drop_column("service_level_bp")
        batch.create_unique_constraint(
            "uq_calibration_entry_v1",
            ["model_run_id", "model", "segment", "lead_time_days", "service_level"],
        )

    with op.batch_alter_table("daily_sales") as batch:
        batch.drop_column("day_status")
        batch.alter_column("units", existing_type=sa.Integer(), nullable=False)

    with op.batch_alter_table("datasets") as batch:
        for column in (
            "content_sha256",
            "gap_report",
            "column_mapping",
            "max_missing_share",
            "closure_day_allowance",
            "missing_day_policy",
            "origin",
        ):
            batch.drop_column(column)
        batch.alter_column("last_day", existing_type=sa.Date(), nullable=False)
        batch.alter_column("first_day", existing_type=sa.Date(), nullable=False)
