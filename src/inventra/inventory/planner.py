"""Supply-aware order planning: the rules that turn supplier terms and stock into a quantity.

Pure functions only (no database); `services.batch.run_recommendations` with `planner="supply"`
loads the inputs and stores the result.

For one store x item with a chosen supplier:

1. **Lead time** L: the item's own lead time for that supplier, else the supplier's default.
2. **Review period** R: the longest gap between the supplier's order weekdays (MON,THU gives
   4); 7 days when the supplier has no order days.
3. **Expected demand** F_W: the daily forecast summed over W = L + R days. Days on the shop's
   declared closing weekdays count as 0. Past the 28-day forecast the last forecast week
   repeats (exact for the Kalman LL+S7 model, which has no trend and a 7-day season).
4. **Safety stock** from the calibrated window errors of the line's segment and service level:
   - when W was calibrated, SS = q_W x sqrt(F_W + 1), exactly as in the grid planner;
   - otherwise the error is **borrowed in units** from the smallest calibrated window W' > W:
     SS = q_W' x sqrt(F_W' + 1), the calibrated safety stock of that longer window. The line
     says "uncertainty borrowed from W=W', not validated". It is never scaled down to the
     shorter window, because that scaling was never measured;
   - when W is longer than every calibrated window, there is no quantity ("lead time beyond
     calibration").
5. **Position** IP = on hand + on order. A count older than the last sales day is rolled
   forward: recorded sales after the count day are subtracted (floored at 0; returns are not
   added back), and the line says so.
6. **Quantity:** raw = max(0, S - IP) with S = F_W + SS. A positive raw quantity is lifted to
   at least the MOQ, then rounded up to whole packs. Each step is kept.
7. **Minimum order value:** per supplier and store, the order total is compared with the
   supplier's minimum; a shortfall is reported, and quantities are never topped up.
8. **Stock check** (`check_stock`): a count that disagrees with the previous count minus sales
   plus receipts by more than 20% and 3 units withholds the quantity ("count this item"); demo
   stock or a count more than 14 days old only adds the warning "stock unverified".
9. **Rule-based lines (mode M0):** when there is no forecast-based quantity (too little
   history, a unit the calibration does not cover, a window beyond calibration), an item with
   the shop's own min/max stock orders up to max once the position is at or below min
   (`min_max_need`).
"""

import itertools
import math
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
from numpy.typing import NDArray

DEFAULT_REVIEW_DAYS = 7
WEEKDAYS = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")
_PACK_TOLERANCE = 1e-9


def review_days(order_weekdays: str | None) -> int:
    """The longest gap in days between consecutive order weekdays (7 without order days)."""
    if not order_weekdays:
        return DEFAULT_REVIEW_DAYS
    days = sorted({WEEKDAYS.index(d) for d in order_weekdays.split(",")})
    if len(days) == 1:
        return 7
    gaps = [b - a for a, b in itertools.pairwise(days)] + [days[0] + 7 - days[-1]]
    return max(gaps)


def extended_path(path: NDArray[np.float64], days: int) -> NDArray[np.float64]:
    """The daily forecast over `days` days; past its end the last 7 days repeat."""
    if days <= len(path):
        return path[:days]
    if len(path) < 7:
        raise ValueError("the forecast path must cover at least one week")
    week = path[-7:]
    extra = np.tile(week, math.ceil((days - len(path)) / 7))[: days - len(path)]
    return np.concatenate([path, extra])


def closed_mask(first_day: date, days: int, closed_weekdays: tuple[int, ...]) -> NDArray[np.bool_]:
    """True for forecast days (starting at `first_day`) that fall on a closing weekday."""
    weekday = (first_day.weekday() + np.arange(days)) % 7
    return np.isin(weekday, closed_weekdays)


def window_demand(
    path: NDArray[np.float64],
    days: int,
    first_day: date,
    closed_weekdays: tuple[int, ...] = (),
) -> float:
    """Expected demand over the next `days` days, with closing weekdays at 0."""
    values = extended_path(path, days).copy()
    values[closed_mask(first_day, days, closed_weekdays)] = 0.0
    return float(np.maximum(values, 0.0).sum())


@dataclass(frozen=True)
class UncertaintyCell:
    """A calibration entry's window, error quantile and recorded status."""

    entry_id: int
    window: int
    error_quantile: float
    status: str
    segment: str
    kind: str = "anchor"


@dataclass(frozen=True)
class Uncertainty:
    """The calibrated cell used for a line and whether it was borrowed from a longer window."""

    cell: UncertaintyCell
    borrowed: bool

    @property
    def label(self) -> str:
        """How the safety stock was obtained, for the line's breakdown and warnings."""
        if self.borrowed:
            return f"uncertainty borrowed from W={self.cell.window}, not validated"
        if self.cell.kind == "interpolated":
            return f"interpolated for W={self.cell.window} between calibrated windows"
        return f"calibrated for W={self.cell.window}"


def pick_uncertainty(cells: list[UncertaintyCell], window: int) -> Uncertainty | None:
    """The cell for exactly `window` days, else the smallest longer one (borrowed), else None."""
    exact = [c for c in cells if c.window == window]
    if exact:
        return Uncertainty(exact[0], borrowed=False)
    longer = sorted((c for c in cells if c.window > window), key=lambda c: c.window)
    return Uncertainty(longer[0], borrowed=True) if longer else None


def safety_stock(
    uncertainty: Uncertainty,
    path: NDArray[np.float64],
    first_day: date,
    closed_weekdays: tuple[int, ...] = (),
) -> tuple[float, float]:
    """(safety stock in units, the expected demand of the window the error is calibrated for)."""
    calibrated_demand = window_demand(path, uncertainty.cell.window, first_day, closed_weekdays)
    return uncertainty.cell.error_quantile * math.sqrt(calibrated_demand + 1.0), calibrated_demand


@dataclass(frozen=True)
class StockPosition:
    """On hand now (after rolling a stale count forward) and where it came from."""

    on_hand: float
    counted_on_hand: float
    counted_on: date
    sold_since_count: float
    days_rolled: int
    source: str

    def note(self) -> str | None:
        """A line note when the count was rolled forward."""
        if self.days_rolled <= 0:
            return None
        return (
            f"count of {self.counted_on} rolled forward {self.days_rolled} days: "
            f"{self.sold_since_count:g} units sold since"
        )


def roll_forward(
    counted: float,
    counted_on: date,
    last_sales_day: date,
    sales_after_count: float,
    source: str,
) -> StockPosition:
    """Subtract recorded sales after the count day, floored at 0 (a count on or after the last
    sales day is used as it is)."""
    days = (last_sales_day - counted_on).days
    if days <= 0:
        return StockPosition(counted, counted, counted_on, 0.0, 0, source)
    return StockPosition(
        max(counted - sales_after_count, 0.0),
        counted,
        counted_on,
        sales_after_count,
        days,
        source,
    )


STOCK_MAX_AGE_DAYS = 14
MISMATCH_UNITS = 3.0
MISMATCH_SHARE = 0.20


@dataclass(frozen=True)
class StockCheck:
    """Whether the stock position can be used for an order quantity."""

    status: str
    detail: str | None = None

    @property
    def ok(self) -> bool:
        """The position passed every check."""
        return self.status == "ok"

    @property
    def withholds(self) -> bool:
        """Only a count that disagrees with the previous one withholds the quantity."""
        return self.status == "count_mismatch"

    def warning(self) -> str | None:
        """ "count this item: …" (quantity withheld) or "stock unverified: …" (quantity kept)."""
        if self.ok:
            return None
        prefix = "count this item" if self.withholds else "stock unverified"
        return f"{prefix}: {self.detail}"


def check_stock(
    is_real: bool,
    counted_on: date,
    last_sales_day: date,
    previous: tuple[float, date] | None = None,
    latest_count: float | None = None,
    sold_between: float = 0.0,
    received_between: float = 0.0,
) -> StockCheck:
    """Can the stock position be trusted?

    - **count_mismatch** (quantity withheld, "count this item"): the latest count differs from
      the previous count minus the sales recorded between them plus the quantity received
      between them by more than 3 units and more than 20% of that expected stock.
    - **no_real_count** (warning "stock unverified", quantity kept): the position is demo stock.
    - **stale_count** (warning "stock unverified", quantity kept): the count is more than 14
      days older than the last sales day.
    """
    if previous is not None and latest_count is not None:
        before, before_day = previous
        expected = max(before - sold_between + received_between, 0.0)
        gap = abs(latest_count - expected)
        if gap > MISMATCH_UNITS and gap > MISMATCH_SHARE * max(expected, 1.0):
            return StockCheck(
                "count_mismatch",
                f"the count of {before_day} ({before:g}) minus {sold_between:g} sold plus "
                f"{received_between:g} received since gives {expected:g}, but "
                f"{latest_count:g} were counted on {counted_on}",
            )
    if not is_real:
        return StockCheck("no_real_count", "the stock is demo-simulated, not a real count")
    age = (last_sales_day - counted_on).days
    if age > STOCK_MAX_AGE_DAYS:
        return StockCheck(
            "stale_count",
            f"the count of {counted_on} is {age} days old (more than {STOCK_MAX_AGE_DAYS})",
        )
    return StockCheck("ok")


def min_max_need(position: float, min_stock: float, max_stock: float) -> float:
    """The shop's own rule (mode M0): order up to max_stock once the position is at or below
    min_stock, else nothing."""
    return max(max_stock - position, 0.0) if position <= min_stock else 0.0


@dataclass(frozen=True)
class QuantitySteps:
    """Each step from the raw need to the quantity to order."""

    raw: float
    after_moq: float
    order_quantity: float
    packs: int

    def to_dict(self) -> dict[str, Any]:
        """For the line's breakdown."""
        return {
            "raw": self.raw,
            "after_moq": self.after_moq,
            "order_quantity": self.order_quantity,
            "packs": self.packs,
        }


def apply_supply_terms(raw: float, moq: float, pack_size: float) -> QuantitySteps:
    """Lift a positive raw quantity to the MOQ, then round up to whole packs (0 stays 0)."""
    if pack_size <= 0:
        raise ValueError("pack_size must be positive")
    raw = max(raw, 0.0)
    if raw <= 0:
        return QuantitySteps(raw, 0.0, 0.0, 0)
    after_moq = max(raw, moq)
    packs = math.ceil(after_moq / pack_size - _PACK_TOLERANCE)
    return QuantitySteps(raw, after_moq, packs * pack_size, packs)


@dataclass(frozen=True)
class SupplierOrder:
    """The total of one supplier's lines for one store, against its minimum order value."""

    supplier_id: str
    store_id: str
    n_lines: int
    total_value: float
    lines_without_cost: int
    currency: str | None
    min_order_value: float | None

    @property
    def shortfall(self) -> float | None:
        """How much the order is below the minimum (None: no minimum, or 0 when met)."""
        if self.min_order_value is None:
            return None
        return max(self.min_order_value - self.total_value, 0.0)

    def to_dict(self) -> dict[str, Any]:
        """For the run's metrics and the purchase-order export."""
        return {
            "supplier_id": self.supplier_id,
            "store_id": self.store_id,
            "n_lines": self.n_lines,
            "total_value": round(self.total_value, 2),
            "lines_without_cost": self.lines_without_cost,
            "currency": self.currency,
            "min_order_value": self.min_order_value,
            "shortfall": None if self.shortfall is None else round(self.shortfall, 2),
        }


def supplier_orders(
    lines: list[dict[str, Any]], suppliers: dict[str, dict[str, Any]]
) -> list[SupplierOrder]:
    """Group lines with a quantity by supplier and store; quantities are never changed here."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for line in lines:
        if line["order_quantity"] > 0:
            groups.setdefault((line["supplier_id"], line["store_id"]), []).append(line)
    out = []
    for (supplier_id, store_id), members in sorted(groups.items()):
        terms = suppliers.get(supplier_id, {})
        priced = [m for m in members if m.get("order_value") is not None]
        out.append(
            SupplierOrder(
                supplier_id=supplier_id,
                store_id=store_id,
                n_lines=len(members),
                total_value=float(sum(m["order_value"] for m in priced)),
                lines_without_cost=len(members) - len(priced),
                currency=terms.get("currency"),
                min_order_value=terms.get("min_order_value"),
            )
        )
    return out
