"""supply planner lines: supplier, terms and stock sources on recommendations

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-24

Adds nullable columns to `recommendations` (and `planner`, "grid" for every existing line) and
lets `inventory_snapshot_id` be NULL, because a supply-planner line may use a stock count
instead. Existing lines keep every value. Downgrade is refused while any supply-planner line
exists, since the old schema cannot hold it.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Apply this revision."""
    with op.batch_alter_table("recommendations") as batch:
        batch.alter_column("inventory_snapshot_id", existing_type=sa.Integer(), nullable=True)
        batch.add_column(sa.Column("planner", sa.String(10), server_default="grid", nullable=False))
        batch.add_column(sa.Column("supplier_id", sa.String(40), nullable=True))
        batch.add_column(sa.Column("moq", sa.Float(), nullable=True))
        batch.add_column(sa.Column("unit_cost", sa.Float(), nullable=True))
        batch.add_column(sa.Column("order_value", sa.Float(), nullable=True))
        batch.add_column(sa.Column("stock_count_id", sa.Integer(), nullable=True))
        batch.add_column(sa.Column("open_orders_import_id", sa.String(36), nullable=True))
        batch.create_foreign_key(
            "fk_recommendations_supplier", "suppliers", ["supplier_id"], ["supplier_id"]
        )
        batch.create_foreign_key(
            "fk_recommendations_stock_count", "stock_counts", ["stock_count_id"], ["id"]
        )
        batch.create_foreign_key(
            "fk_recommendations_open_orders", "catalog_imports", ["open_orders_import_id"], ["id"]
        )


def downgrade() -> None:
    """Revert this revision; refused while supply-planner lines exist."""
    supply = (
        op.get_bind()
        .execute(sa.text("SELECT COUNT(*) FROM recommendations WHERE planner <> 'grid'"))
        .scalar_one()
    )
    if supply:
        raise RuntimeError(
            f"cannot downgrade: {supply} recommendations come from the supply planner"
        )
    with op.batch_alter_table("recommendations") as batch:
        batch.drop_constraint("fk_recommendations_open_orders", type_="foreignkey")
        batch.drop_constraint("fk_recommendations_stock_count", type_="foreignkey")
        batch.drop_constraint("fk_recommendations_supplier", type_="foreignkey")
        for name in (
            "open_orders_import_id",
            "stock_count_id",
            "order_value",
            "unit_cost",
            "moq",
            "supplier_id",
            "planner",
        ):
            batch.drop_column(name)
        batch.alter_column("inventory_snapshot_id", existing_type=sa.Integer(), nullable=False)
