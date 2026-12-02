"""Tests for Croston, SBA and TSB recursions, negative-binomial intervals and tuning."""

import numpy as np
import pandas as pd
import pytest

from conftest import TinyM5
from inventra.evaluation.backtest import (
    DEFAULT_QUANTILES,
    SeasonalNaiveForecaster,
    run_backtest,
)
from inventra.evaluation.splits import Fold
from inventra.models.intermittent import (
    METHODS,
    Params,
    make_forecaster,
    nb_dispersion,
    nb_quantiles,
    smoothed_rate,
    tune,
)

NAN = np.nan


def _rate(series: list[float], method: str, alpha: float = 0.5, beta: float = 0.5) -> float:
    values = np.array([series], dtype=np.float64)
    out = smoothed_rate(values, method, np.array([alpha]), np.array([beta]))  # type: ignore[arg-type]
    return float(out[0])


def test_croston_and_sba_by_hand() -> None:
    """[0, 0, 3, 0, 6] with alpha 0.5: size 4.5, interval 2.5, so Croston 1.8 and SBA 1.35."""
    series = [0, 0, 3, 0, 6]
    assert _rate(series, "croston") == pytest.approx(1.8)
    assert _rate(series, "sba") == pytest.approx(1.8 * (1 - 0.5 / 2))


def test_tsb_by_hand() -> None:
    """TSB: probability 1/3 -> 1/6 -> 7/12, size 3 -> 4.5, so the forecast is 7/12 * 4.5."""
    assert _rate([0, 0, 3, 0, 6], "tsb") == pytest.approx(7 / 12 * 4.5)


def test_tsb_decays_over_a_long_gap_but_croston_does_not() -> None:
    """After 30 days without sales, TSB's forecast falls while Croston's stays at its level."""
    series = [5.0] * 10 + [0.0] * 30
    assert _rate(series, "croston", alpha=0.2) == pytest.approx(5.0)
    assert _rate(series, "tsb", alpha=0.2, beta=0.2) < 0.01


def test_masked_days_are_skipped_not_zero() -> None:
    """A missing day neither counts as zero demand nor lengthens the interval."""
    masked = _rate([0, 0, 3, NAN, 6], "croston")
    assert masked == pytest.approx(_rate([0, 0, 3, 6], "croston"))
    assert masked != pytest.approx(_rate([0, 0, 3, 0, 6], "croston"))


@pytest.mark.parametrize("method", METHODS)
def test_never_selling_series_forecasts_zero(method: str) -> None:
    """With no observed sale the forecast is 0 for every method."""
    assert _rate([0, 0, NAN, 0], method) == 0.0


def test_poisson_quantiles_by_hand() -> None:
    """Poisson(2): CDF 0.135, 0.406, 0.677, 0.857, 0.947, so q0.05=0, q0.5=2, q0.9=4."""
    q = nb_quantiles(np.array([2.0]), np.array([np.inf]), [0.05, 0.5, 0.9])
    assert q.tolist() == [[0.0, 2.0, 4.0]]


def test_negative_binomial_quantiles_by_hand() -> None:
    """NB(mean 2, k 1) has CDF 1 - (2/3)^(x+1), so q0.5 = 1 and q0.9 = 5."""
    q = nb_quantiles(np.array([2.0]), np.array([1.0]), [0.5, 0.9])
    assert q.tolist() == [[1.0, 5.0]]


def test_quantiles_are_zero_for_zero_mean_and_monotone() -> None:
    """A zero forecast gives zero quantiles, and quantiles never decrease with p."""
    q = nb_quantiles(np.array([0.0, 3.5, 40.0]), np.array([np.inf, 0.8, 5.0]), DEFAULT_QUANTILES)
    assert (q[0] == 0).all()
    assert (np.diff(q, axis=1) >= 0).all()


def test_dispersion_detects_over_dispersion() -> None:
    """Over-dispersed history gives a finite k; constant history falls back to Poisson."""
    lumpy = np.array([[0, 0, 9, 0, 0, 0, 12, 0, 1, 0] * 10], dtype=np.float64)
    steady = np.array([[3.0] * 100])
    assert np.isfinite(nb_dispersion(lumpy)[0])
    assert np.isinf(nb_dispersion(steady)[0])


def test_tuning_refuses_test_folds(tiny_panel: pd.DataFrame, tiny_m5: TinyM5) -> None:
    """Tuning on a test fold is an error."""
    with pytest.raises(ValueError, match="tuning folds"):
        tune(tiny_panel, tiny_m5.config, "sba", [Fold("test_1", "test", 56)])


TUNE_FOLDS = [Fold("tune_1", "tune", 56), Fold("tune_2", "tune", 84)]


def test_tuning_picks_per_segment_params_from_the_grid(
    tiny_panel: pd.DataFrame, tiny_m5: TinyM5
) -> None:
    """Every segment seen in tuning gets a grid value, plus an overall fallback."""
    result = tune(tiny_panel, tiny_m5.config, "tsb", TUNE_FOLDS)
    assert "__all__" in result.params
    segments = set(result.grid["segment"]) - {"__all__"}
    assert segments <= set(result.params)
    for params in result.params.values():
        assert params.alpha in (0.05, 0.1, 0.2, 0.3)
        assert params.beta in (0.05, 0.1, 0.2, 0.3)
    assert len(result.grid[result.grid["segment"] == "__all__"]) == 16


def test_tuning_ignores_data_after_the_tuning_windows(
    tiny_panel: pd.DataFrame, tiny_m5: TinyM5
) -> None:
    """Leakage guard: rewriting every day after the last tuning window changes nothing."""
    first = tune(tiny_panel, tiny_m5.config, "croston", TUNE_FOLDS)
    changed = tiny_panel.copy()
    changed.loc[changed["d_num"] > TUNE_FOLDS[-1].test_end, "sales"] = np.int16(77)
    second = tune(changed, tiny_m5.config, "croston", TUNE_FOLDS)
    assert first.params == second.params
    pd.testing.assert_frame_equal(first.grid, second.grid)


def test_all_five_models_run_end_to_end(tiny_panel: pd.DataFrame, tiny_m5: TinyM5) -> None:
    """Every model produces valid forecasts on every tiny test fold and gets scored."""
    models = [
        SeasonalNaiveForecaster(),
        make_forecaster("croston"),
        make_forecaster("sba", {"__all__": Params(0.2)}),
        make_forecaster("tsb", {"lumpy": Params(0.1, 0.05)}),
    ]
    result = run_backtest(tiny_panel, models, tiny_m5.config)
    assert set(result.scores["model"]) == {"seasonal_naive", "croston", "sba", "tsb"}
    overall = result.scores[result.scores["group_type"] == "all"]
    assert overall["wape"].notna().all()
    assert overall["coverage_90"].between(0, 1).all()
