"""Tests for window demand, empirical calibration and the Kalman window distribution."""

import numpy as np
import pandas as pd
import pytest

from inventra.inventory import leadtime as lt
from inventra.models.kalman import fit, system


def _paths(point: np.ndarray, quantiles: dict[float, np.ndarray] | None = None) -> lt.FoldPaths:
    n = point.shape[0]
    return lt.FoldPaths(
        "test_1",
        "test",
        100,
        np.array([f"s{i}" for i in range(n)]),
        point,
        quantiles or {},
        np.array(["smooth"] * n),
    )


def test_extend_paths_repeats_the_last_week() -> None:
    """Days beyond 28 repeat the final week, so weekly patterns continue exactly."""
    week = np.arange(7.0)
    path = np.tile(week, 4)[None, :]
    assert np.array_equal(lt.extend_paths(path, 42)[0, 28:], np.tile(week, 2))


def test_window_table_sums_and_horizon_cut() -> None:
    """Forecast and actual are summed over the window; windows past the data are dropped."""
    point = np.ones((2, 28))
    days = list(range(1, 140))
    sales = pd.DataFrame(2.0, index=["s0", "s1"], columns=days)
    stock = pd.DataFrame(False, index=["s0", "s1"], columns=days)
    stock.loc["s1", 105] = True
    table = lt.window_table([_paths(point)], sales, stock, (0, 7, 21), 9, 120, "m")
    assert sorted(table["offset"].unique()) == [0, 7]
    first = table[table["offset"] == 0]
    assert first["forecast"].tolist() == [9.0, 9.0] and first["actual"].tolist() == [18.0, 18.0]
    assert first["has_stockout"].tolist() == [False, True]


def _windows(kind: str = "tune", end: int = 50) -> pd.DataFrame:
    actual = np.arange(10, dtype=float)
    return pd.DataFrame(
        {
            "model": "m",
            "fold": "tune_1",
            "kind": kind,
            "id": [f"s{i}" for i in range(10)],
            "segment": ["smooth"] * 5 + ["lumpy"] * 5,
            "offset": 0,
            "window": 9,
            "start_day": end - 8,
            "end_day": end,
            "forecast": np.full(10, 3.0),
            "actual": actual,
            "has_stockout": False,
        }
    )


def test_calibration_quantiles_by_hand_and_fallback() -> None:
    """Errors are (A - F) / sqrt(F + 1) = (A - 3) / 2; unknown segments use the pooled value."""
    table = lt.calibrate(_windows(), [0.5], first_test_cutoff=60)
    smooth = table[(table["segment"] == "smooth")]["q"].iloc[0]
    assert smooth == pytest.approx(np.median((np.arange(5) - 3) / 2))
    pooled = lt.lookup_quantile(table, "m", 9, ["unknown"], 0.5)[0]
    assert pooled == pytest.approx(np.median((np.arange(10) - 3) / 2))
    assert lt.empirical_safety_stock(np.array([3.0]), np.array([1.5]))[0] == pytest.approx(3.0)


def test_calibration_refuses_test_windows_and_late_windows() -> None:
    """Calibration may only use tuning windows that end by the first test cutoff."""
    with pytest.raises(ValueError, match="tuning-fold"):
        lt.calibrate(_windows(kind="test"), [0.9], first_test_cutoff=60)
    with pytest.raises(ValueError, match="after the first test cutoff"):
        lt.calibrate(_windows(end=61), [0.9], first_test_cutoff=60)


def test_calibration_ignores_test_period_sales() -> None:
    """Leakage guard: windows are cut at the first test cutoff, so later sales change nothing."""
    point = np.ones((2, 28))
    sales = pd.DataFrame(1.0, index=["s0", "s1"], columns=range(1, 200))
    stock = pd.DataFrame(False, index=sales.index, columns=sales.columns)
    tune = lt.FoldPaths(
        "tune_1", "tune", 100, np.array(["s0", "s1"]), point, {}, np.array(["smooth"] * 2)
    )
    first = lt.calibrate(lt.window_table([tune], sales, stock, (0, 7, 14), 9, 120, "m"), [0.9], 120)
    sales.loc[:, 121:] = 99.0
    second = lt.calibrate(
        lt.window_table([tune], sales, stock, (0, 7, 14), 9, 120, "m"), [0.9], 120
    )
    pd.testing.assert_frame_equal(first, second)


def test_kalman_window_variance_matches_monte_carlo() -> None:
    """The analytic window variance matches simulated paths from the same state-space model."""
    rng = np.random.default_rng(4)
    y = 5 + np.tile([0, 1, 2, 0, -1, 1, 0.0], 60)[:400] + rng.normal(0, 1, 400)
    model = fit(np.array(["a"]), y[None, :], "ll_s7", fixed=(0.01, 0.001))
    mean, var = lt.kalman_window_moments(model, offset=3, window=9)
    sys = system("ll_s7")
    s2 = float(model.sigma2[0])
    q = np.diag([0.01, 0.001, 0, 0, 0, 0, 0]) * s2
    draws = 40_000
    state = rng.multivariate_normal(model.state[0], model.cov[0] * s2, size=draws)
    total = np.zeros(draws)
    for h in range(12):
        if h >= 3:
            total += state @ sys.Z + rng.normal(0, np.sqrt(s2), draws)
        state = state @ sys.T.T + rng.multivariate_normal(np.zeros(7), q, size=draws)
    assert mean[0] == pytest.approx(total.mean(), rel=0.02)
    assert var[0] == pytest.approx(total.var(), rel=0.04)


def test_sum_of_daily_quantiles_overstates_the_window_quantile() -> None:
    """For independent N(1, 1) days, adding daily 95% quantiles gives about 18.5 for a
    7-day window, versus 7 + 1.645 * sqrt(7) = 11.4 for the true window quantile."""
    z = 1.6448536
    fp = _paths(np.ones((1, 28)), {0.95: np.full((1, 28), 1 + z)})
    contrast = lt.sum_of_daily_quantiles(fp, 0.95, 0, 7)[0]
    true = lt.gaussian_window_quantile(np.array([7.0]), np.array([7.0]), 0.95)[0]
    assert contrast == pytest.approx(7 * (1 + z))
    assert true == pytest.approx(7 + z * np.sqrt(7))
    assert contrast > true + 5


def test_window_pinball_by_hand() -> None:
    """Pinball: 2(1-a)(q-y) when over, 2a(y-q) when under."""
    loss = lt.window_pinball(np.array([10.0, 20.0]), np.array([12.0, 12.0]), 0.9)
    assert loss == pytest.approx((2 * 0.1 * 2 + 2 * 0.9 * 8) / 2)
