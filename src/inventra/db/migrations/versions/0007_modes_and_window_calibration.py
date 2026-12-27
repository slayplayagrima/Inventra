"""calibration windows, recommendation modes and stock checks, item min/max stock

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-27

- `calibration_entries`: `window_days` (W = L + R; filled from the existing rows), `kind`
  ("anchor" for every existing row, or "interpolated") and `n_origins` (NULL when unknown).
- `recommendations`: `mode` (M0, M1 or M2 for supply-planner lines; NULL for grid lines),
  `stock_check` (NULL for grid lines) and a nullable `calibration_entry_id` (an M0 line follows
  the shop's min/max rule and uses no calibration entry).
- `catalog_items`: optional `min_stock` and `max_stock`.

Existing rows keep every value. Downgrade is refused while any row uses what the old schema
cannot hold.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0007"
down_revision: str | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Apply this revision."""
    with op.batch_alter_table("calibration_entries") as batch:
        batch.add_column(sa.Column("window_days", sa.Integer(), nullable=True))
        batch.add_column(sa.Column("kind", sa.String(20), server_default="anchor", nullable=False))
        batch.add_column(sa.Column("n_origins", sa.Integer(), nullable=True))
    op.execute("UPDATE calibration_entries SET window_days = lead_time_days + review_days")
    with op.batch_alter_table("calibration_entries") as batch:
        batch.alter_column("window_days", existing_type=sa.Integer(), nullable=False)
    with op.batch_alter_table("recommendations") as batch:
        batch.alter_column("calibration_entry_id", existing_type=sa.Integer(), nullable=True)
        batch.add_column(sa.Column("mode", sa.String(4), nullable=True))
        batch.add_column(sa.Column("stock_check", sa.String(20), nullable=True))
    with op.batch_alter_table("catalog_items") as batch:
        batch.add_column(sa.Column("min_stock", sa.Float(), nullable=True))
        batch.add_column(sa.Column("max_stock", sa.Float(), nullable=True))


BLOCKERS = (
    ("calibration entries are interpolated", "calibration_entries WHERE kind <> 'anchor'"),
    ("recommendations have a mode", "recommendations WHERE mode IS NOT NULL"),
    (
        "recommendations have no calibration entry",
        "recommendations WHERE calibration_entry_id IS NULL",
    ),
    (
        "runs are validation or monitoring runs",
        "model_runs WHERE kind IN ('validation', 'monitoring')",
    ),
    (
        "items have a min or max stock",
        "catalog_items WHERE min_stock IS NOT NULL OR max_stock IS NOT NULL",
    ),
)


def downgrade() -> None:
    """Revert this revision; refused while any row needs the new columns."""
    bind = op.get_bind()
    for what, where in BLOCKERS:
        count = bind.execute(sa.text(f"SELECT COUNT(*) FROM {where}")).scalar_one()
        if count:
            raise RuntimeError(f"cannot downgrade: {count} {what}")
    with op.batch_alter_table("catalog_items") as batch:
        batch.drop_column("max_stock")
        batch.drop_column("min_stock")
    with op.batch_alter_table("recommendations") as batch:
        batch.drop_column("stock_check")
        batch.drop_column("mode")
        batch.alter_column("calibration_entry_id", existing_type=sa.Integer(), nullable=False)
    with op.batch_alter_table("calibration_entries") as batch:
        batch.drop_column("n_origins")
        batch.drop_column("kind")
        batch.drop_column("window_days")
