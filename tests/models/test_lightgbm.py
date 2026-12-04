"""Tests for the LightGBM forecaster, its training boundaries and save/load."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import TinyM5
from inventra.evaluation.backtest import run_backtest
from inventra.evaluation.masks import fold_masks, history_frame
from inventra.evaluation.splits import Fold, split_fold
from inventra.models.lightgbm_model import (
    QUANTILES6,
    LGBMConfig,
    LightGBMForecaster,
    TrainedModel,
    train,
    training_origins,
)
from inventra.models.lightgbm_study import CONFIGS, run_study

FOLD = Fold("test_x", "test", 112)
SMALL = LGBMConfig(min_data_in_leaf=20, max_rounds=40, early_stopping_rounds=10, num_threads=2)


def _fold_data(panel: pd.DataFrame, tiny: TinyM5) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_rows, test_rows = split_fold(panel, FOLD)
    history = history_frame(train_rows, fold_masks(train_rows, test_rows, FOLD, tiny.config))
    future = test_rows.drop(columns=["sales"])
    return history, future


def test_training_origins_keep_every_target_before_the_cutoff() -> None:
    """Weekly origins end 28 days before the cutoff, and 52 fit in a long history."""
    origins = training_origins(1773)
    assert len(origins) == 52
    assert max(origins) + 28 == 1773
    assert np.all(np.diff(sorted(origins)) == 7)
    assert training_origins(60) == [32]


def test_training_uses_only_unmasked_targets_up_to_the_cutoff(
    tiny_panel: pd.DataFrame, tiny_m5: TinyM5
) -> None:
    """Every training row's target is on or before the cutoff and masked targets are dropped."""
    history, _ = _fold_data(tiny_panel, tiny_m5)
    model = train(history, None, SMALL, [0.5], n_origins=8)
    origins = training_origins(FOLD.cutoff_day, 8)
    assert model.metadata["cutoff_day"] == FOLD.cutoff_day
    assert model.metadata["origins"] == [min(origins), max(origins)]
    target = history.pivot_table(index="id", columns="d_num", values="target", dropna=False)
    expected = sum(int(target.loc[:, o + 1 : o + 28].notna().to_numpy().sum()) for o in origins)
    assert model.metadata["n_training_rows"] == expected
    assert "not_inventory_ready" in model.metadata


def test_end_to_end_backtest_has_valid_non_crossing_quantiles(
    tiny_panel: pd.DataFrame, tiny_m5: TinyM5
) -> None:
    """The harness accepts LightGBM forecasts on all six quantiles (it rejects crossing)."""
    model = LightGBMForecaster(config=SMALL, n_origins=8)
    result = run_backtest(tiny_panel, [model], tiny_m5.config, folds=[FOLD], quantiles=QUANTILES6)
    overall = result.scores[result.scores["group_type"] == "all"].iloc[0]
    assert np.isfinite(overall["mase"])
    assert 0 <= overall["coverage_90"] <= 1


def test_forecasts_do_not_depend_on_the_test_window(
    tiny_panel: pd.DataFrame, tiny_m5: TinyM5
) -> None:
    """Leakage guard: rewriting every day after the cutoff leaves the forecasts unchanged."""
    first = run_backtest(
        tiny_panel,
        [LightGBMForecaster(config=SMALL, n_origins=8)],
        tiny_m5.config,
        folds=[FOLD],
        quantiles=QUANTILES6,
    ).predictions
    changed = tiny_panel.copy()
    changed.loc[changed["d_num"] > FOLD.cutoff_day, "sales"] = np.int16(60)
    second = run_backtest(
        changed,
        [LightGBMForecaster(config=SMALL, n_origins=8)],
        tiny_m5.config,
        folds=[FOLD],
        quantiles=QUANTILES6,
    ).predictions
    columns = ["point", *(f"q{p:g}" for p in QUANTILES6)]
    pd.testing.assert_frame_equal(first[columns], second[columns])


def test_save_and_load_give_identical_predictions(
    tiny_panel: pd.DataFrame, tiny_m5: TinyM5, tmp_path: Path
) -> None:
    """A saved model reloads with the same schema and predicts exactly the same values."""
    history, future = _fold_data(tiny_panel, tiny_m5)
    model = train(history, None, SMALL, QUANTILES6, n_origins=8)
    model.save(tmp_path / "m")
    loaded = TrainedModel.load(tmp_path / "m")
    assert loaded.schema == model.schema
    pd.testing.assert_frame_equal(
        model.predict(history, future, QUANTILES6), loaded.predict(history, future, QUANTILES6)
    )


def test_load_refuses_a_mismatched_schema(
    tiny_panel: pd.DataFrame, tiny_m5: TinyM5, tmp_path: Path
) -> None:
    """A model whose saved feature list differs from the current builder is rejected."""
    history, _ = _fold_data(tiny_panel, tiny_m5)
    train(history, None, SMALL, [0.5], n_origins=8).save(tmp_path / "m")
    schema = json.loads((tmp_path / "m" / "schema.json").read_text())
    schema["features"] = schema["features"][::-1]
    (tmp_path / "m" / "schema.json").write_text(json.dumps(schema))
    with pytest.raises(ValueError, match="schema"):
        TrainedModel.load(tmp_path / "m")


def test_predict_requires_trained_quantiles(tiny_panel: pd.DataFrame, tiny_m5: TinyM5) -> None:
    """Asking for a quantile the model was not trained for is an error."""
    history, future = _fold_data(tiny_panel, tiny_m5)
    model = train(history, None, SMALL, [0.5], n_origins=8)
    with pytest.raises(ValueError, match="no quantile models"):
        model.predict(history, future, [0.9])


def test_study_grid_and_tuning_folds_requirement(tiny_panel: pd.DataFrame, tiny_m5: TinyM5) -> None:
    """The study tunes 4 configurations and refuses to run without tuning folds."""
    assert {(c.num_leaves, c.min_data_in_leaf) for c in CONFIGS} == {
        (31, 100),
        (31, 500),
        (63, 100),
        (63, 500),
    }
    with pytest.raises(ValueError, match="tuning folds"):
        run_study(tiny_panel, tiny_m5.config, n_boot=50)
