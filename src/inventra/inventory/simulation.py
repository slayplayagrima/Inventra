"""Day-by-day lost-sales inventory simulation. Every result is SIMULATED.

Each day d, for all series at once:

1. Orders due today arrive (an order placed on day d arrives at the start of day d + L).
2. If d is a decision day, the policy places an order using only information available before
   day d's demand (its target levels are precomputed from forecasts made at or before d).
3. Demand is met from stock. Unmet demand is lost (no backorders).
4. End-of-day stock is recorded.

Metrics: fill rate (units met / units demanded), stockout days (positive demand not fully
met), cycle service level (share of R-day cycles without a stockout day), average end-of-day
stock, days of cover and the number of orders.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SimulationResult:
    """Daily (series, day) arrays from one simulated policy run."""

    demand: NDArray[np.float64]
    sold: NDArray[np.float64]
    on_hand_end: NDArray[np.float64]
    ordered: NDArray[np.float64]
    simulated: bool = True

    @property
    def stockout(self) -> NDArray[np.bool_]:
        """Days with unmet positive demand."""
        return (self.demand > 0) & (self.sold < self.demand)


def simulate_order_up_to(
    demand: NDArray[np.float64],
    levels: NDArray[np.float64],
    start_stock: NDArray[np.float64],
    lead_time: int,
    review: int,
    case_pack: int = 1,
) -> SimulationResult:
    """Simulate (R, S). `levels` is (series, n_reviews): S at each review day 0, R, 2R, ..."""
    n_days = demand.shape[1]
    return _run(demand, start_stock, lead_time, case_pack, n_days, review, levels=levels)


def simulate_reorder_point(
    demand: NDArray[np.float64],
    points: NDArray[np.float64],
    quantities: NDArray[np.float64],
    start_stock: NDArray[np.float64],
    lead_time: int,
    case_pack: int = 1,
) -> SimulationResult:
    """Simulate (s, Q), checked daily. `points` and `quantities` are (series, day)."""
    n_days = demand.shape[1]
    return _run(
        demand, start_stock, lead_time, case_pack, n_days, 1, points=points, quantities=quantities
    )


def _run(
    demand: NDArray[np.float64],
    start_stock: NDArray[np.float64],
    lead_time: int,
    case_pack: int,
    n_days: int,
    review: int,
    levels: NDArray[np.float64] | None = None,
    points: NDArray[np.float64] | None = None,
    quantities: NDArray[np.float64] | None = None,
) -> SimulationResult:
    if lead_time < 0 or review < 1 or case_pack < 1:
        raise ValueError("lead_time >= 0, review >= 1 and case_pack >= 1 are required")
    n_series = demand.shape[0]
    on_hand = start_stock.astype(np.float64).copy()
    arrivals = np.zeros((n_series, n_days + lead_time + 1))
    sold = np.zeros_like(demand)
    end = np.zeros_like(demand)
    ordered = np.zeros_like(demand)
    for day in range(n_days):
        on_hand += arrivals[:, day]
        on_order = arrivals[:, day + 1 :].sum(axis=1)
        position = on_hand + on_order
        if levels is not None and day % review == 0:
            target = levels[:, day // review]
            qty = np.ceil(np.maximum(target - position, 0.0) / case_pack) * case_pack
        elif points is not None and quantities is not None:
            qty = np.where(
                position <= points[:, day],
                np.ceil(np.maximum(quantities[:, day], 1.0) / case_pack) * case_pack,
                0.0,
            )
        else:
            qty = np.zeros(n_series)
        if lead_time == 0:
            on_hand += qty
        else:
            arrivals[:, day + lead_time] += qty
        ordered[:, day] = qty
        sold[:, day] = np.minimum(demand[:, day], on_hand)
        on_hand -= sold[:, day]
        end[:, day] = on_hand
    return SimulationResult(demand.astype(np.float64), sold, end, ordered)


def summarise(
    result: SimulationResult, review: int, mask: NDArray[np.bool_] | None = None
) -> dict[str, NDArray[np.float64]]:
    """Per-series sums over the days in `mask` (all days if None) for pooled metrics."""
    keep = np.ones_like(result.demand, dtype=bool) if mask is None else mask
    n_days = keep.sum(axis=1)
    stockout = result.stockout & keep
    cycles = result.demand.shape[1] // review
    cycle_hit = stockout[:, : cycles * review].reshape(-1, cycles, review).any(axis=2)
    cycle_keep = keep[:, : cycles * review].reshape(-1, cycles, review).all(axis=2)
    return {
        "demand": (result.demand * keep).sum(axis=1),
        "sold": (result.sold * keep).sum(axis=1),
        "stock_days": (result.on_hand_end * keep).sum(axis=1),
        "days": n_days.astype(np.float64),
        "stockout_days": stockout.sum(axis=1).astype(np.float64),
        "cycles": cycle_keep.sum(axis=1).astype(np.float64),
        "cycles_ok": (cycle_keep & ~cycle_hit).sum(axis=1).astype(np.float64),
        "orders": ((result.ordered > 0) & keep).sum(axis=1).astype(np.float64),
    }
