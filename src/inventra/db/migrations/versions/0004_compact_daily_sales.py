"""compact daily sales: implied rows left out, price change points, per-store calendar

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-24

Upgrade re-encodes every dataset's dense daily rows with `inventra.db.sparse` (the same code
the loader uses), so existing data is stored exactly as a fresh load would store it. Downgrade
decodes them and writes every dense row back, so it loses nothing.
"""

from collections.abc import Sequence
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import sqlalchemy as sa
from alembic import op

from inventra.db.sparse import Encoded, decode, encode

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

CHUNK = 50_000


def _units(value: float) -> int | float | None:
    if np.isnan(value):
        return None
    return int(value) if float(value).is_integer() else float(value)


def _day(value: Any) -> date:
    return pd.Timestamp(value).date()


def _insert(table: sa.TableClause, records: list[dict[str, Any]]) -> None:
    bind = op.get_bind()
    for start in range(0, len(records), CHUNK):
        bind.execute(table.insert(), records[start : start + CHUNK])


def _dataset_ids() -> list[str]:
    rows = op.get_bind().execute(sa.text("SELECT id FROM datasets ORDER BY id")).all()
    return [r[0] for r in rows]


def _dense_rows(dataset_id: str) -> pd.DataFrame:
    rows = op.get_bind().execute(
        sa.text(
            "SELECT d.series_id, s.store_id, d.day, d.d_num, d.units, d.returns_units, "
            "d.day_status, d.sell_price, d.snap, d.event_name FROM daily_sales d "
            "JOIN series s ON s.id = d.series_id WHERE s.dataset_id = :d"
        ),
        {"d": dataset_id},
    )
    return pd.DataFrame(
        rows.all(),
        columns=[
            "series_id",
            "store_id",
            "day",
            "d_num",
            "units",
            "returns_units",
            "day_status",
            "sell_price",
            "snap",
            "event_name",
        ],
    )


def upgrade() -> None:
    """Apply this revision; every dataset's rows are re-encoded."""
    op.create_table(
        "series_prices",
        sa.Column("series_id", sa.String(length=100), nullable=False),
        sa.Column("from_day", sa.Date(), nullable=False),
        sa.Column("price", sa.Float(), nullable=True),
        sa.ForeignKeyConstraint(["series_id"], ["series.id"]),
        sa.PrimaryKeyConstraint("series_id", "from_day"),
    )
    op.create_table(
        "calendar_days",
        sa.Column("dataset_id", sa.String(length=64), nullable=False),
        sa.Column("store_id", sa.String(length=20), nullable=False),
        sa.Column("day", sa.Date(), nullable=False),
        sa.Column("snap", sa.Integer(), nullable=False),
        sa.Column("event_name", sa.String(length=60), nullable=True),
        sa.ForeignKeyConstraint(["dataset_id"], ["datasets.id"]),
        sa.ForeignKeyConstraint(["store_id"], ["stores.id"]),
        sa.PrimaryKeyConstraint("dataset_id", "store_id", "day"),
    )
    with op.batch_alter_table("datasets") as batch:
        batch.add_column(sa.Column("implicit_zero_status", sa.String(20), nullable=True))
        batch.add_column(sa.Column("first_d_num", sa.Integer(), nullable=True))
    with op.batch_alter_table("series") as batch:
        batch.add_column(sa.Column("first_day", sa.Date(), nullable=True))

    encoded: dict[str, Encoded] = {}
    for dataset_id in _dataset_ids():
        dense = _dense_rows(dataset_id)
        if not dense.empty:
            encoded[dataset_id] = encode(dense)

    bind = op.get_bind()
    bind.execute(sa.text("DELETE FROM daily_sales"))
    with op.batch_alter_table("daily_sales") as batch:
        batch.drop_column("event_name")
        batch.drop_column("snap")
        batch.drop_column("sell_price")

    sales = sa.table(
        "daily_sales",
        sa.column("series_id"),
        sa.column("day", sa.Date()),
        sa.column("d_num"),
        sa.column("units"),
        sa.column("returns_units"),
        sa.column("day_status"),
    )
    prices = sa.table(
        "series_prices",
        sa.column("series_id"),
        sa.column("from_day", sa.Date()),
        sa.column("price"),
    )
    calendar = sa.table(
        "calendar_days",
        sa.column("dataset_id"),
        sa.column("store_id"),
        sa.column("day", sa.Date()),
        sa.column("snap"),
        sa.column("event_name"),
    )
    for dataset_id, compact in encoded.items():
        _insert(
            sales,
            [
                {
                    "series_id": sid,
                    "day": _day(day),
                    "d_num": int(d_num),
                    "units": _units(units),
                    "returns_units": _units(returns),
                    "day_status": str(status),
                }
                for sid, day, d_num, units, returns, status in compact.sales.itertuples(
                    index=False, name=None
                )
            ],
        )
        _insert(
            prices,
            [
                {
                    "series_id": sid,
                    "from_day": _day(day),
                    "price": None if np.isnan(p) else float(p),
                }
                for sid, day, p in compact.prices.itertuples(index=False, name=None)
            ],
        )
        _insert(
            calendar,
            [
                {
                    "dataset_id": dataset_id,
                    "store_id": store,
                    "day": _day(day),
                    "snap": int(snap),
                    "event_name": None if pd.isna(event) else str(event),
                }
                for store, day, snap, event in compact.calendar.itertuples(index=False, name=None)
            ],
        )
        for sid, first in compact.first_days.items():
            bind.execute(
                sa.text("UPDATE series SET first_day = :f WHERE id = :s").bindparams(
                    sa.bindparam("f", type_=sa.Date())
                ),
                {"f": first, "s": sid},
            )
        bind.execute(
            sa.text(
                "UPDATE datasets SET implicit_zero_status = :z, first_d_num = :n, "
                "first_day = :a, last_day = :b WHERE id = :d"
            ).bindparams(sa.bindparam("a", type_=sa.Date()), sa.bindparam("b", type_=sa.Date())),
            {
                "z": compact.implicit_zero_status,
                "n": compact.first_d_num,
                "a": compact.first_day,
                "b": compact.last_day,
                "d": dataset_id,
            },
        )


def downgrade() -> None:
    """Revert this revision; every dense row is rebuilt, so nothing is lost."""
    bind = op.get_bind()
    dense_by_dataset: dict[str, pd.DataFrame] = {}
    for dataset_id in _dataset_ids():
        meta = bind.execute(
            sa.text(
                "SELECT first_day, last_day, implicit_zero_status, first_d_num FROM datasets "
                "WHERE id = :d"
            ),
            {"d": dataset_id},
        ).one()
        series = bind.execute(
            sa.text("SELECT id, store_id, first_day FROM series WHERE dataset_id = :d"),
            {"d": dataset_id},
        ).all()
        if meta.first_day is None or meta.last_day is None or not series:
            continue
        frame = pd.DataFrame
        dense_by_dataset[dataset_id] = decode(
            sales=frame(
                bind.execute(
                    sa.text(
                        "SELECT d.series_id, d.day, d.d_num, d.units, d.returns_units, "
                        "d.day_status FROM daily_sales d JOIN series s ON s.id = d.series_id "
                        "WHERE s.dataset_id = :d"
                    ),
                    {"d": dataset_id},
                ).all(),
                columns=["series_id", "day", "d_num", "units", "returns_units", "day_status"],
            ),
            prices=frame(
                bind.execute(
                    sa.text(
                        "SELECT p.series_id, p.from_day, p.price FROM series_prices p "
                        "JOIN series s ON s.id = p.series_id WHERE s.dataset_id = :d"
                    ),
                    {"d": dataset_id},
                ).all(),
                columns=["series_id", "from_day", "price"],
            ),
            calendar=frame(
                bind.execute(
                    sa.text(
                        "SELECT store_id, day, snap, event_name FROM calendar_days "
                        "WHERE dataset_id = :d"
                    ),
                    {"d": dataset_id},
                ).all(),
                columns=["store_id", "day", "snap", "event_name"],
            ),
            first_days={s.id: None if s.first_day is None else _day(s.first_day) for s in series},
            stores={s.id: s.store_id for s in series},
            implicit_zero_status=meta.implicit_zero_status or "observed",
            first_day=_day(meta.first_day),
            last_day=_day(meta.last_day),
            first_d_num=meta.first_d_num if meta.first_d_num is not None else 1,
        )

    bind.execute(sa.text("DELETE FROM daily_sales"))
    with op.batch_alter_table("daily_sales") as batch:
        batch.add_column(sa.Column("sell_price", sa.Float(), nullable=True))
        batch.add_column(sa.Column("snap", sa.Integer(), nullable=False))
        batch.add_column(sa.Column("event_name", sa.String(length=60), nullable=True))

    sales = sa.table(
        "daily_sales",
        sa.column("series_id"),
        sa.column("day", sa.Date()),
        sa.column("d_num"),
        sa.column("units"),
        sa.column("returns_units"),
        sa.column("day_status"),
        sa.column("sell_price"),
        sa.column("snap"),
        sa.column("event_name"),
    )
    for dense in dense_by_dataset.values():
        _insert(
            sales,
            [
                {
                    "series_id": sid,
                    "day": _day(day),
                    "d_num": int(d_num),
                    "units": _units(units),
                    "returns_units": _units(returns),
                    "day_status": str(status),
                    "sell_price": None if np.isnan(price) else float(price),
                    "snap": int(snap),
                    "event_name": None if pd.isna(event) else str(event),
                }
                for sid, _store, day, d_num, units, returns, status, price, snap, event in (
                    dense.itertuples(index=False, name=None)
                )
            ],
        )

    with op.batch_alter_table("series") as batch:
        batch.drop_column("first_day")
    with op.batch_alter_table("datasets") as batch:
        batch.drop_column("first_d_num")
        batch.drop_column("implicit_zero_status")
    op.drop_table("calendar_days")
    op.drop_table("series_prices")
