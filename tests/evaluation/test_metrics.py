"""Tests for the masked accuracy metrics, against hand-computed values."""

import math

import numpy as np
import pytest

from inventra.evaluation import metrics

ALL = [True, True, True]


def test_wape_and_bias_by_hand() -> None:
    """WAPE = 2/6 and bias = 0 on the full set; masking the zero day changes both."""
    y, f = [2, 0, 4], [1, 1, 4]
    assert metrics.wape(y, f, ALL) == pytest.approx(2 / 6)
    assert metrics.bias(y, f, ALL) == pytest.approx(0.0)
    scored = [True, False, True]
    assert metrics.wape(y, f, scored) == pytest.approx(1 / 6)
    assert metrics.bias(y, f, scored) == pytest.approx(-1 / 6)


def test_masked_days_do_not_count() -> None:
    """A huge error on a masked day has no effect on any metric."""
    scored = [True, False, True]
    base = metrics.wape([2, 0, 4], [1, 1, 4], scored)
    assert metrics.wape([2, 999, 4], [1, 1, 4], scored) == pytest.approx(base)


def test_zero_demand_gives_nan_not_zero() -> None:
    """WAPE and bias are undefined when scored actuals sum to zero."""
    assert math.isnan(metrics.wape([0, 0], [1, 0], [True, True]))
    assert math.isnan(metrics.bias([0, 0], [1, 0], [True, True]))


def test_seasonal_naive_scale_and_mase() -> None:
    """Scale is the lag-7 in-sample MAE, skipping missing pairs; MASE divides MAE by it."""
    history = np.arange(1, 15, dtype=float)
    assert metrics.seasonal_naive_scale(history) == pytest.approx(7.0)
    history[3] = np.nan
    assert metrics.seasonal_naive_scale(history) == pytest.approx(7.0)
    assert metrics.mase([10, 12], [8, 12], [True, True], 2.0) == pytest.approx(0.5)


def test_undefined_mase_is_nan() -> None:
    """A constant history has zero scale, so MASE is undefined (reported, not dropped)."""
    scale = metrics.seasonal_naive_scale(np.full(20, 3.0))
    assert math.isnan(scale)
    assert math.isnan(metrics.mase([1], [2], [True], scale))


def test_pinball_by_hand() -> None:
    """Q_p = 2(1-p)(f-y) when over, 2p(y-f) when under; Q_0.5 equals the absolute error."""
    assert metrics.pinball([3], [5], 0.9, [True]) == pytest.approx(0.4)
    assert metrics.pinball([5], [3], 0.9, [True]) == pytest.approx(3.6)
    assert metrics.pinball([5, 1], [3, 4], 0.5, [True, True]) == pytest.approx(2.5)
    with pytest.raises(ValueError):
        metrics.pinball([1], [1], 1.0, [True])


def test_coverage_and_width() -> None:
    """Two of three actuals fall inside their intervals; mean width is 2."""
    y = [1, 5, 3]
    lower, upper = [0, 0, 2], [2, 2, 4]
    assert metrics.coverage(y, lower, upper, ALL) == pytest.approx(2 / 3)
    assert metrics.mean_width(lower, upper, ALL) == pytest.approx(2.0)
