"""The supply planner's rules, on hand-written numbers."""

from datetime import date

import numpy as np
import pytest

from inventra.inventory import planner

MONDAY = date(2024, 3, 4)


@pytest.mark.parametrize(
    ("days", "expected"),
    [(None, 7), ("", 7), ("MON", 7), ("MON,THU", 4), ("MON,TUE,WED,THU,FRI", 3), ("TUE,SAT", 4)],
)
def test_the_review_period_is_the_longest_gap_between_order_days(
    days: str | None, expected: int
) -> None:
    assert planner.review_days(days) == expected


def test_window_demand_repeats_the_last_week_and_skips_closed_days() -> None:
    week = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    path = np.tile(week, 4)  # 28 days starting on a Monday
    assert planner.window_demand(path, 7, MONDAY) == 28.0
    assert planner.window_demand(path, 35, MONDAY) == 5 * 28.0  # day 29+ repeats the last week
    # Saturdays (6.0) closed: 6 Saturdays in 45 days from a Monday (days 6, 13, ..., 41)
    closed = planner.window_demand(path, 45, MONDAY, closed_weekdays=(5,))
    full = planner.window_demand(path, 45, MONDAY)
    assert full - closed == pytest.approx(6.0 * 6)
    with pytest.raises(ValueError, match="at least one week"):
        planner.extended_path(np.ones(5), 10)


def _cells() -> list[planner.UncertaintyCell]:
    return [
        planner.UncertaintyCell(1, 9, 1.2, "validated", "smooth"),
        planner.UncertaintyCell(2, 14, 1.5, "not_validated", "smooth"),
    ]


def test_uncertainty_is_exact_borrowed_from_a_longer_window_or_missing() -> None:
    exact = planner.pick_uncertainty(_cells(), 9)
    assert exact is not None and not exact.borrowed and exact.label == "calibrated for W=9"
    borrowed = planner.pick_uncertainty(_cells(), 10)
    assert borrowed is not None and borrowed.borrowed and borrowed.cell.window == 14
    assert borrowed.label == "uncertainty borrowed from W=14, not validated"
    assert planner.pick_uncertainty(_cells(), 15) is None


def test_borrowed_safety_stock_is_the_calibrated_windows_in_units() -> None:
    path = np.full(28, 2.0)
    borrowed = planner.pick_uncertainty(_cells(), 10)
    assert borrowed is not None
    ss, demand = planner.safety_stock(borrowed, path, MONDAY)
    # the 14-day window's own safety stock: q_14 x sqrt(F_14 + 1), not rescaled to 10 days
    assert demand == 28.0
    assert ss == pytest.approx(1.5 * np.sqrt(29.0))


def test_a_stale_count_is_rolled_forward_by_recorded_sales() -> None:
    rolled = planner.roll_forward(30.0, date(2024, 3, 1), date(2024, 3, 5), 12.0, "stock count")
    assert (rolled.on_hand, rolled.days_rolled) == (18.0, 4)
    assert rolled.note() == "count of 2024-03-01 rolled forward 4 days: 12 units sold since"
    floor = planner.roll_forward(5.0, date(2024, 3, 1), date(2024, 3, 5), 12.0, "stock count")
    assert floor.on_hand == 0.0
    fresh = planner.roll_forward(5.0, date(2024, 3, 5), date(2024, 3, 5), 0.0, "stock count")
    assert fresh.on_hand == 5.0 and fresh.note() is None


@pytest.mark.parametrize(
    ("raw", "moq", "pack", "after_moq", "quantity", "packs"),
    [
        (0.0, 20.0, 10.0, 0.0, 0.0, 0),  # no need: nothing, even with an MOQ
        (-3.0, 0.0, 6.0, 0.0, 0.0, 0),
        (3.2, 20.0, 10.0, 20.0, 20.0, 2),  # lifted to the MOQ
        (23.0, 20.0, 10.0, 23.0, 30.0, 3),  # rounded up to whole packs
        (24.0, 25.0, 10.0, 25.0, 30.0, 3),  # an MOQ off the pack grid still ends on a pack
        (12.0, 0.0, 12.0, 12.0, 12.0, 1),  # exactly one pack
    ],
)
def test_quantity_goes_raw_then_moq_then_packs(
    raw: float, moq: float, pack: float, after_moq: float, quantity: float, packs: int
) -> None:
    steps = planner.apply_supply_terms(raw, moq, pack)
    assert (steps.after_moq, steps.order_quantity, steps.packs) == (after_moq, quantity, packs)


def test_supplier_totals_flag_a_shortfall_and_never_change_quantities() -> None:
    lines = [
        {"supplier_id": "A", "store_id": "S", "order_quantity": 20.0, "order_value": 17.0},
        {"supplier_id": "A", "store_id": "S", "order_quantity": 48.0, "order_value": None},
        {"supplier_id": "A", "store_id": "S", "order_quantity": 0.0, "order_value": 0.0},
        {"supplier_id": "B", "store_id": "S", "order_quantity": 12.0, "order_value": 14.4},
    ]
    suppliers = {"A": {"currency": "GBP", "min_order_value": 150.0}, "B": {"currency": "GBP"}}
    a, b = planner.supplier_orders(lines, suppliers)
    assert a.to_dict() == {
        "supplier_id": "A",
        "store_id": "S",
        "n_lines": 2,
        "total_value": 17.0,
        "lines_without_cost": 1,
        "currency": "GBP",
        "min_order_value": 150.0,
        "shortfall": 133.0,
    }
    assert b.shortfall is None
    assert [line["order_quantity"] for line in lines] == [20.0, 48.0, 0.0, 12.0]
