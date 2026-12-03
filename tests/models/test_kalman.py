"""Tests for the Kalman filter forecasters and the Step 4 study helpers."""

import warnings

import numpy as np
import pandas as pd
import pytest

from conftest import TinyM5
from inventra.evaluation.backtest import DEFAULT_QUANTILES, run_backtest
from inventra.evaluation.splits import Fold
from inventra.models.kalman import (
    days_to_adjust,
    fit,
    forecast_moments,
    kalman_filter,
    make_kalman,
    steady_state_gain,
)
from inventra.models.kalman_study import SelectedKalman, run_study

FOLD = Fold("test_x", "test", 56)


def _preds(values: list[float], variant: str, ratios: list[float]) -> np.ndarray:
    out = kalman_filter(
        np.array([values], dtype=np.float64),
        variant,  # type: ignore[arg-type]
        np.array([ratios]),
        record=True,
    )
    assert out.predictions is not None
    return out.predictions[0]


def test_local_level_steps_by_hand() -> None:
    """With a diffuse start and q = 1, the third prediction is 2 + (2/3)(4 - 2) = 10/3."""
    preds = _preds([2.0, 4.0, 0.0], "ll", [1.0])
    assert preds[1] == pytest.approx(2.0, abs=1e-5)
    assert preds[2] == pytest.approx(10 / 3, abs=1e-5)


def test_steady_state_gain_closed_form() -> None:
    """q = 0.1 gives P = (q + sqrt(q^2 + 4q)) / 2 = 0.37016 and gain P / (P + 1) = 0.27016."""
    assert steady_state_gain(0.1) == pytest.approx(0.270156, abs=1e-6)
    assert steady_state_gain(0.001) < steady_state_gain(1.0)
    assert days_to_adjust(1.0) < days_to_adjust(0.001)


def test_local_level_matches_exponential_smoothing_in_steady_state() -> None:
    """Once converged, the filtered level follows SES with alpha = the steady-state gain."""
    rng = np.random.default_rng(0)
    y = 5 + rng.normal(0, 1, 600)
    out = kalman_filter(y[None, :], "ll", np.array([[0.1]]), record=True)
    assert out.level is not None
    level = out.level[0]
    alpha = steady_state_gain(0.1)
    ses = level[299]
    for t in range(300, 600):
        ses = ses + alpha * (y[t] - ses)
        assert ses == pytest.approx(level[t], abs=1e-6)


def test_missing_days_skip_the_update() -> None:
    """A missing day leaves the local-level prediction unchanged instead of pulling it to 0."""
    preds = _preds([3.0, 3.0, 3.0, np.nan, 9.0], "ll", [0.5])
    assert preds[4] == pytest.approx(preds[3])
    zeros = _preds([3.0, 3.0, 3.0, 0.0, 9.0], "ll", [0.5])
    assert zeros[4] < preds[4]


def test_mle_recovers_the_noise_ratio_on_simulated_data() -> None:
    """On simulated local-level series with q = 0.1, the grid MLE picks q near 0.1."""
    rng = np.random.default_rng(1)
    n_series, n_days = 20, 1500
    level = 20 + np.cumsum(rng.normal(0, np.sqrt(0.1), (n_series, n_days)), axis=1)
    y = level + rng.normal(0, 1, (n_series, n_days))
    model = fit(np.array([f"s{i}" for i in range(n_series)]), y, "ll")
    neighbours = [10**-1.5, 10**-1.0, 10**-0.5]
    assert any(np.isclose(np.median(model.ratios[:, 0]), q) for q in neighbours)
    assert np.median(model.sigma2) == pytest.approx(1.0, rel=0.2)


@pytest.mark.parametrize(
    ("variant", "kwargs", "params"),
    [
        (
            "ll_s7",
            {"level": "llevel", "seasonal": 7, "stochastic_seasonal": True},
            [1.0, 0.05, 0.01],
        ),
        ("llt", {"level": "lltrend"}, [1.0, 0.05, 1e-4]),
    ],
)
def test_cross_check_against_statsmodels(
    variant: str, kwargs: dict[str, object], params: list[float]
) -> None:
    """On 2 series with missing days, one-step predictions match statsmodels after day 60."""
    from statsmodels.tsa.statespace.structural import UnobservedComponents

    rng = np.random.default_rng(3)
    week = np.array([0, 1, 2, 0, -1, 3, 1.0])
    for series in range(2):
        n = 300
        y = (
            10
            + np.cumsum(rng.normal(0, 0.2, n))
            + np.tile(week, n // 7 + 1)[:n]
            + rng.normal(0, 1, n)
        )
        y[[40, 41, 150 + series]] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reference = UnobservedComponents(y, **kwargs).filter(params).forecasts[0]
        ours = _preds(list(y), variant, params[1:])
        np.testing.assert_allclose(ours[60:], reference[60:], atol=1e-6)


def test_forecast_variance_grows_with_horizon() -> None:
    """Predictive variance never shrinks as the horizon lengthens."""
    rng = np.random.default_rng(2)
    model = fit(np.array(["a"]), rng.poisson(4, (1, 400)).astype(float), "llt")
    _, variances = forecast_moments(model, 28)
    assert (np.diff(variances[0]) >= -1e-9).all()


def test_kalman_forecasts_ignore_the_test_window(tiny_panel: pd.DataFrame, tiny_m5: TinyM5) -> None:
    """Leakage guard: rewriting every day after the cutoff leaves Kalman forecasts unchanged."""
    models = [make_kalman("ll"), make_kalman("ll_s7", "gaussian")]
    first = run_backtest(tiny_panel, models, tiny_m5.config, folds=[FOLD]).predictions
    changed = tiny_panel.copy()
    changed.loc[changed["d_num"] > FOLD.cutoff_day, "sales"] = np.int16(40)
    models = [make_kalman("ll"), make_kalman("ll_s7", "gaussian")]
    second = run_backtest(changed, models, tiny_m5.config, folds=[FOLD]).predictions
    columns = ["point", *(f"q{p:g}" for p in DEFAULT_QUANTILES)]
    pd.testing.assert_frame_equal(first[columns], second[columns])


def test_all_variants_and_interval_types_run_end_to_end(
    tiny_panel: pd.DataFrame, tiny_m5: TinyM5
) -> None:
    """Every variant with both interval types passes the harness checks on every tiny fold."""
    cache: dict = {}  # type: ignore[type-arg]
    models = [
        make_kalman(v, i, cache=cache if v == "ll" else {})
        for v in ("ll", "ll_s7", "llt")
        for i in ("empirical", "gaussian")
    ]
    result = run_backtest(tiny_panel, models, tiny_m5.config)
    overall = result.scores[result.scores["group_type"] == "all"]
    assert set(overall["model"]) == {
        "kalman_ll",
        "kalman_ll_gauss",
        "kalman_ll_s7",
        "kalman_ll_s7_gauss",
        "kalman_llt",
        "kalman_llt_gauss",
    }
    assert overall["coverage_90"].between(0, 1).all()


def test_masked_days_as_zero_changes_the_forecast(
    tiny_panel: pd.DataFrame, tiny_m5: TinyM5
) -> None:
    """Feeding masked days as zeros lowers the stockout series' forecast versus skipping them."""
    fold = Fold("test_x", "test", 84)
    skip = make_kalman("ll", name="skip")
    zero = make_kalman("ll", missing="zero", name="zero")
    preds = run_backtest(tiny_panel, [skip, zero], tiny_m5.config, folds=[fold]).predictions
    series = tiny_m5.kinds["stockout"]
    mean = preds[preds["id"] == series].groupby("model")["point"].mean()
    assert mean["zero"] < mean["skip"]


def test_selected_kalman_uses_each_segments_variant(
    tiny_panel: pd.DataFrame, tiny_m5: TinyM5
) -> None:
    """The selected forecaster routes each series to its segment's variant."""
    members = {v: make_kalman(v) for v in ("ll", "llt")}
    selected = SelectedKalman("kalman_selected", members, {"smooth": "llt"}, "ll")
    run_backtest(tiny_panel, [selected], tiny_m5.config, folds=[FOLD])
    train = tiny_panel[tiny_panel["d_num"] <= FOLD.cutoff_day]
    from inventra.evaluation.segments import segments_at_cutoff

    segments = segments_at_cutoff(train, FOLD.cutoff_day)["segment"].astype(str)
    assert selected.used.get("llt", 0) == int((segments == "smooth").sum())
    assert selected.used.get("ll", 0) == int((segments != "smooth").sum())


def test_study_needs_tuning_folds(tiny_panel: pd.DataFrame, tiny_m5: TinyM5) -> None:
    """The study refuses to run without tuning folds rather than tuning on test folds."""
    with pytest.raises(ValueError, match="tuning folds"):
        run_study(tiny_panel, tiny_m5.config, n_boot=50)
