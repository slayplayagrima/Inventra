"""Replenishment policies and traceable order recommendations.

**Order-up-to (R, S), the primary policy.** At each review (every R days):

    S  = F_W + SS                (W = L + R days of expected demand, plus safety stock)
    IP = on_hand + on_order      (inventory position; lost sales, so no backorders)
    Q  = max(0, S - IP), rounded up to a multiple of the case pack

**Reorder point (s, Q), for comparison.** Checked daily: when IP <= s = F_L + SS_L, order a
fixed quantity Q (the forecast demand over R days, rounded up to the case pack).

Every recommendation carries its full breakdown and assumptions, so it can be explained and
audited.
"""

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

ASSUMPTIONS: tuple[str, ...] = (
    "lost sales (no backorders)",
    "fixed, known supplier lead time",
    "review every R days",
    "unlimited supplier capacity",
    "recorded sales used as demand (stockout-censored)",
    "forecast uncertainty from empirical lead-time errors calibrated on tuning folds",
    "daily forecast bands are not used as safety stock",
)


def round_up_to_pack(quantity: NDArray[np.float64], case_pack: int) -> NDArray[np.float64]:
    """Round positive quantities up to whole case packs (0 stays 0)."""
    if case_pack < 1:
        raise ValueError("case_pack must be at least 1")
    return np.ceil(np.maximum(quantity, 0.0) / case_pack) * case_pack


def order_up_to(
    window_forecast: NDArray[np.float64],
    safety_stock: NDArray[np.float64],
    on_hand: NDArray[np.float64],
    on_order: NDArray[np.float64],
    case_pack: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return (S, raw Q, rounded Q) for the order-up-to policy."""
    level = np.maximum(window_forecast + safety_stock, 0.0)
    raw = np.maximum(level - (on_hand + on_order), 0.0)
    return level, raw, round_up_to_pack(raw, case_pack)


def reorder_point(
    lead_forecast: NDArray[np.float64],
    safety_stock: NDArray[np.float64],
    position: NDArray[np.float64],
    order_quantity: NDArray[np.float64],
    case_pack: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (s, Q to order now): order the fixed quantity when IP <= s."""
    point = np.maximum(lead_forecast + safety_stock, 0.0)
    fixed = round_up_to_pack(np.maximum(order_quantity, 1.0), case_pack)
    return point, np.where(position <= point, fixed, 0.0)


@dataclass(frozen=True)
class Recommendation:
    """One order recommendation with every input needed to recompute it."""

    series_id: str
    model: str
    segment: str
    lead_time_days: int
    review_days: int
    service_level: float
    expected_demand_lead_time: float
    expected_demand_protection_window: float
    safety_stock: float
    safety_stock_method: str
    uncertainty_validated: bool
    order_up_to_level: float
    on_hand: float
    on_order: float
    inventory_position: float
    order_quantity_raw: float
    case_pack: int
    order_quantity: float
    warnings: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = field(default=ASSUMPTIONS)

    def to_dict(self) -> dict[str, Any]:
        """Plain dictionary for the API and reports."""
        return asdict(self)


def recommend(
    *,
    series_id: str,
    model: str,
    segment: str,
    daily_forecast: NDArray[np.float64],
    error_quantile: float,
    validated: bool,
    on_hand: float,
    on_order: float,
    lead_time: int,
    review: int,
    service_level: float,
    case_pack: int = 1,
) -> Recommendation:
    """Order-up-to recommendation from a daily forecast path and a calibrated error quantile."""
    window = lead_time + review
    if len(daily_forecast) < window:
        raise ValueError("the forecast must cover the lead time plus the review period")
    f_window = float(np.sum(daily_forecast[:window]))
    f_lead = float(np.sum(daily_forecast[:lead_time]))
    ss = float(error_quantile * np.sqrt(max(f_window, 0.0) + 1.0))
    level, raw, rounded = order_up_to(
        np.array([f_window]), np.array([ss]), np.array([on_hand]), np.array([on_order]), case_pack
    )
    warnings = (
        () if validated else ("uncertainty not validated for this segment and service level",)
    )
    return Recommendation(
        series_id=series_id,
        model=model,
        segment=segment,
        lead_time_days=lead_time,
        review_days=review,
        service_level=service_level,
        expected_demand_lead_time=f_lead,
        expected_demand_protection_window=f_window,
        safety_stock=ss,
        safety_stock_method="empirical lead-time errors (tuning folds, per segment)",
        uncertainty_validated=validated,
        order_up_to_level=float(level[0]),
        on_hand=on_hand,
        on_order=on_order,
        inventory_position=on_hand + on_order,
        order_quantity_raw=float(raw[0]),
        case_pack=case_pack,
        order_quantity=float(rounded[0]),
        warnings=warnings,
    )
