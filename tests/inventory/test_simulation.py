"""Tests for the lost-sales inventory simulation."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from inventra.inventory.simulation import (
    simulate_order_up_to,
    simulate_reorder_point,
    summarise,
)


def test_hand_traced_order_up_to() -> None:
    """Start 5, demand 2/day, S = 10, L = 2, R = 7: a stockout on days 5-8, then recovery."""
    demand = np.full((1, 10), 2.0)
    result = simulate_order_up_to(demand, np.array([[10.0, 10.0]]), np.array([5.0]), 2, 7)
    assert result.ordered[0].tolist() == [5, 0, 0, 0, 0, 0, 0, 10, 0, 0]
    assert result.sold[0].tolist() == [2, 2, 2, 2, 2, 0, 0, 0, 0, 2]
    assert result.on_hand_end[0].tolist() == [3, 1, 4, 2, 0, 0, 0, 0, 0, 8]
    assert result.stockout[0].tolist() == [False] * 5 + [True] * 4 + [False]
    sums = summarise(result, review=7)
    assert sums["sold"][0] / sums["demand"][0] == 0.6
    assert sums["cycles"][0] == 1 and sums["cycles_ok"][0] == 0


def test_zero_lead_time_arrives_the_same_day() -> None:
    """With L = 0 the order is available before that day's demand."""
    result = simulate_order_up_to(np.array([[4.0, 4.0]]), np.array([[4.0]]), np.array([0.0]), 0, 7)
    assert result.sold[0].tolist() == [4, 0]


def test_reorder_point_trace() -> None:
    """Order 6 whenever the position falls to 2 or below; it arrives one day later."""
    demand = np.full((1, 6), 2.0)
    result = simulate_reorder_point(
        demand, np.full((1, 6), 2.0), np.full((1, 6), 6.0), np.array([4.0]), lead_time=1
    )
    assert result.ordered[0].tolist() == [0, 6, 0, 0, 6, 0]
    assert result.sold[0].tolist() == [2, 2, 2, 2, 2, 2]


@settings(max_examples=40, deadline=None)
@given(
    demand=st.lists(st.lists(st.integers(0, 9), min_size=21, max_size=21), min_size=1, max_size=5),
    level=st.integers(0, 40),
    start=st.integers(0, 20),
    lead=st.integers(0, 6),
)
def test_vectorised_matches_single_series_and_invariants(
    demand: list[list[int]], level: int, start: int, lead: int
) -> None:
    """Property: batched results equal one-series runs; stock is never negative; sold <= demand."""
    d = np.array(demand, dtype=np.float64)
    levels = np.full((d.shape[0], 3), float(level))
    starts = np.full(d.shape[0], float(start))
    batch = simulate_order_up_to(d, levels, starts, lead, 7)
    for i in range(d.shape[0]):
        single = simulate_order_up_to(d[i : i + 1], levels[i : i + 1], starts[i : i + 1], lead, 7)
        assert np.array_equal(single.sold[0], batch.sold[i])
        assert np.array_equal(single.on_hand_end[0], batch.on_hand_end[i])
    assert (batch.on_hand_end >= 0).all()
    assert (batch.sold <= d).all()


def test_orders_never_depend_on_future_demand() -> None:
    """Changing demand after day 10 leaves every order on days 0-10 unchanged."""
    rng = np.random.default_rng(0)
    demand = rng.poisson(3, (4, 28)).astype(float)
    levels = np.full((4, 4), 30.0)
    first = simulate_order_up_to(demand, levels, np.full(4, 10.0), 2, 7)
    changed = demand.copy()
    changed[:, 11:] = 50
    second = simulate_order_up_to(changed, levels, np.full(4, 10.0), 2, 7)
    assert np.array_equal(first.ordered[:, :11], second.ordered[:, :11])


def test_summarise_respects_the_mask() -> None:
    """Masked-out days are excluded from every sum."""
    result = simulate_order_up_to(
        np.full((1, 14), 1.0), np.array([[20.0, 20.0]]), np.array([20.0]), 1, 7
    )
    mask = np.zeros((1, 14), dtype=bool)
    mask[:, :7] = True
    sums = summarise(result, 7, mask)
    assert sums["demand"][0] == 7 and sums["days"][0] == 7 and sums["cycles"][0] == 1
