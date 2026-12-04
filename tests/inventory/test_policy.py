"""Tests for the order-up-to and reorder-point formulas and recommendations."""

import numpy as np
import pytest

from inventra.inventory.policy import (
    ASSUMPTIONS,
    order_up_to,
    recommend,
    reorder_point,
    round_up_to_pack,
)


def a(*values: float) -> np.ndarray:
    return np.array(values, dtype=np.float64)


def test_order_up_to_by_hand() -> None:
    """S = 10 + 3 = 13; IP = 4 + 2 = 6; Q = 7, rounded up to packs of 5 gives 10."""
    level, raw, rounded = order_up_to(a(10), a(3), a(4), a(2), case_pack=5)
    assert (level[0], raw[0], rounded[0]) == (13.0, 7.0, 10.0)


def test_order_is_never_negative_and_level_never_below_zero() -> None:
    """Plenty of stock means no order; negative safety stock cannot push S below zero."""
    level, raw, rounded = order_up_to(a(10, 2), a(3, -5), a(20, 0), a(0, 0))
    assert raw.tolist() == [0.0, 0.0] and rounded.tolist() == [0.0, 0.0]
    assert level[1] == 0.0


def test_case_pack_rounding() -> None:
    """Quantities round up to whole packs; zero stays zero; a pack below 1 is invalid."""
    assert round_up_to_pack(a(0, 1, 5, 6), 5).tolist() == [0, 5, 5, 10]
    with pytest.raises(ValueError):
        round_up_to_pack(a(1), 0)


def test_reorder_point_triggers_only_at_or_below_s() -> None:
    """Orders the fixed quantity when the position is at or below s = F_L + SS_L."""
    point, order = reorder_point(a(5, 5, 5), a(1, 1, 1), a(6, 7, 2), a(4, 4, 4), case_pack=3)
    assert point.tolist() == [6, 6, 6]
    assert order.tolist() == [6, 0, 6]


def test_recommendation_breakdown_adds_up() -> None:
    """Every number in the breakdown is consistent with the order quantity."""
    rec = recommend(
        series_id="x",
        model="kalman_ll_s7",
        segment="smooth",
        daily_forecast=np.full(20, 2.0),
        error_quantile=1.0,
        validated=True,
        on_hand=10,
        on_order=3,
        lead_time=7,
        review=7,
        service_level=0.95,
    )
    assert rec.expected_demand_lead_time == 14.0
    assert rec.expected_demand_protection_window == 28.0
    assert rec.safety_stock == pytest.approx(np.sqrt(29.0))
    assert rec.inventory_position == 13.0
    assert rec.order_quantity_raw == pytest.approx(rec.order_up_to_level - rec.inventory_position)
    assert rec.order_quantity == np.ceil(rec.order_quantity_raw)
    assert rec.warnings == ()
    assert rec.to_dict()["assumptions"] == ASSUMPTIONS


def test_unvalidated_uncertainty_is_flagged_and_short_forecasts_refused() -> None:
    """Recommendations warn when calibration failed and refuse forecasts shorter than L + R."""
    common = dict(
        series_id="x",
        model="sba",
        segment="lumpy",
        error_quantile=0.5,
        on_hand=0.0,
        on_order=0.0,
        lead_time=2,
        review=7,
        service_level=0.98,
    )
    rec = recommend(daily_forecast=np.ones(9), validated=False, **common)  # type: ignore[arg-type]
    assert rec.warnings and "not validated" in rec.warnings[0]
    with pytest.raises(ValueError, match="lead time plus the review"):
        recommend(daily_forecast=np.ones(5), validated=True, **common)  # type: ignore[arg-type]
