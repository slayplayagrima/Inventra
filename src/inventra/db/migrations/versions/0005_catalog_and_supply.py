"""catalog and supply: items, SKU aliases, suppliers, supply terms, open orders, stock counts

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-24

Adds seven tables and changes none of the existing ones. Downgrade drops them (and the catalog
and supply data they hold); sales, runs and stock snapshots are untouched either way.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _written() -> list[sa.Column[object]]:
    return [
        sa.Column("import_id", sa.String(36), sa.ForeignKey("catalog_imports.id"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    ]


def upgrade() -> None:
    """Apply this revision."""
    op.create_table(
        "catalog_imports",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("kind", sa.String(20), nullable=False),
        sa.Column("file_name", sa.String(120), nullable=False),
        sa.Column("content_sha256", sa.String(64), nullable=False),
        sa.Column("n_rows", sa.Integer(), nullable=False),
        sa.Column("report", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "catalog_items",
        sa.Column("item_id", sa.String(60), primary_key=True),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("unit", sa.String(10), server_default="piece", nullable=False),
        sa.Column("dept_id", sa.String(40), nullable=True),
        sa.Column("cat_id", sa.String(40), nullable=True),
        sa.Column("status", sa.String(20), server_default="active", nullable=False),
        *_written(),
    )
    op.create_table(
        "item_aliases",
        sa.Column("alias_code", sa.String(60), primary_key=True),
        sa.Column("item_id", sa.String(60), sa.ForeignKey("catalog_items.item_id"), nullable=False),
        sa.Column("reason", sa.String(20), server_default="renamed", nullable=False),
        sa.Column("note", sa.Text(), nullable=True),
        *_written(),
    )
    op.create_index("ix_item_aliases_item_id", "item_aliases", ["item_id"])
    op.create_table(
        "suppliers",
        sa.Column("supplier_id", sa.String(40), primary_key=True),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("currency", sa.String(3), nullable=True),
        sa.Column("min_order_value", sa.Float(), nullable=True),
        sa.Column("default_lead_time_days", sa.Integer(), nullable=True),
        sa.Column("order_weekdays", sa.String(30), nullable=True),
        *_written(),
    )
    op.create_table(
        "item_suppliers",
        sa.Column(
            "item_id", sa.String(60), sa.ForeignKey("catalog_items.item_id"), primary_key=True
        ),
        sa.Column(
            "supplier_id", sa.String(40), sa.ForeignKey("suppliers.supplier_id"), primary_key=True
        ),
        sa.Column("supplier_sku", sa.String(60), nullable=True),
        sa.Column("pack_size", sa.Float(), server_default="1", nullable=False),
        sa.Column("moq", sa.Float(), server_default="0", nullable=False),
        sa.Column("unit_cost", sa.Float(), nullable=True),
        sa.Column("lead_time_days", sa.Integer(), nullable=True),
        sa.Column("preferred", sa.Boolean(), server_default="0", nullable=False),
        *_written(),
    )
    op.create_table(
        "open_order_lines",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("import_id", sa.String(36), sa.ForeignKey("catalog_imports.id"), nullable=False),
        sa.Column("as_of_day", sa.Date(), nullable=False),
        sa.Column("order_ref", sa.String(60), nullable=False),
        sa.Column(
            "supplier_id", sa.String(40), sa.ForeignKey("suppliers.supplier_id"), nullable=False
        ),
        sa.Column("store_id", sa.String(20), sa.ForeignKey("stores.id"), nullable=False),
        sa.Column("item_id", sa.String(60), sa.ForeignKey("catalog_items.item_id"), nullable=False),
        sa.Column("qty_ordered", sa.Float(), nullable=False),
        sa.Column("qty_received", sa.Float(), server_default="0", nullable=False),
        sa.Column("order_day", sa.Date(), nullable=True),
        sa.Column("expected_day", sa.Date(), nullable=True),
        sa.UniqueConstraint("import_id", "order_ref", "store_id", "item_id"),
    )
    op.create_index("ix_open_order_lines_as_of", "open_order_lines", ["as_of_day", "import_id"])
    op.create_index("ix_open_order_lines_item_id", "open_order_lines", ["item_id"])
    op.create_table(
        "stock_counts",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("import_id", sa.String(36), sa.ForeignKey("catalog_imports.id"), nullable=False),
        sa.Column("store_id", sa.String(20), sa.ForeignKey("stores.id"), nullable=False),
        sa.Column("item_id", sa.String(60), sa.ForeignKey("catalog_items.item_id"), nullable=False),
        sa.Column("counted_on", sa.Date(), nullable=False),
        sa.Column("on_hand", sa.Float(), nullable=False),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_stock_counts_key", "stock_counts", ["store_id", "item_id", "counted_on"])


def downgrade() -> None:
    """Revert this revision: drop the catalog and supply tables."""
    for table in (
        "stock_counts",
        "open_order_lines",
        "item_suppliers",
        "suppliers",
        "item_aliases",
        "catalog_items",
        "catalog_imports",
    ):
        op.drop_table(table)
