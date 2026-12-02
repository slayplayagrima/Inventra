"""Tests for per-fold availability masks and the no-flags-as-features rule."""

import numpy as np
import pandas as pd
import pytest

from inventra.config import PipelineConfig
from inventra.data.availability import add_availability_flags
from inventra.evaluation.masks import (
    assert_no_flag_columns,
    fold_masks,
    history_frame,
    training_flags,
)
from inventra.evaluation.splits import Fold, LeakageError, split_fold

CONFIG = PipelineConfig(profile_end_day=100, rate_window_days=28)
RUN = (100, 129)


def _panel() -> pd.DataFrame:
    """A fast seller with a 30-day zero run on days 100..129, plus a steady seller."""
    n_days = 160
    fast = np.full(n_days, 5, dtype=np.int16)
    fast[RUN[0] - 1 : RUN[1]] = 0
    steady = np.full(n_days, 2, dtype=np.int16)
    frame = pd.DataFrame(
        {
            "id": np.repeat(["fast", "steady"], n_days),
            "d_num": np.tile(np.arange(1, n_days + 1), 2).astype(np.int16),
            "date": np.tile(pd.date_range("2012-01-01", periods=n_days).to_numpy(), 2),
            "sales": np.concatenate([fast, steady]),
            "sell_price": np.float32(1.0),
        }
    )
    return add_availability_flags(frame, CONFIG)


def _days(frame: pd.DataFrame, mask: np.ndarray, series: str) -> list[int]:
    rows = frame.loc[mask & (frame["id"] == series).to_numpy(), "d_num"]
    return sorted(int(day) for day in rows)


def test_full_history_flags_the_whole_run() -> None:
    """Sanity check: on the full history the 30-day run is a probable stockout."""
    panel = _panel()
    flagged = panel.loc[panel["is_probable_stockout"] & (panel["id"] == "fast"), "d_num"]
    assert sorted(flagged.tolist()) == list(range(RUN[0], RUN[1] + 1))


def test_run_crossing_the_cutoff_is_judged_on_training_days_only() -> None:
    """At cutoff 105 only 6 zero days are visible, below the 7-day minimum, so none is flagged."""
    panel = _panel()
    fold = Fold("test_x", "test", 105)
    train, test = split_fold(panel, fold)
    masks = fold_masks(train, test, fold, CONFIG)
    assert _days(train, masks.train_probable_stockout, "fast") == []
    assert train.loc[train["id"] == "fast", "is_probable_stockout"].sum() == 6


def test_long_enough_visible_run_is_flagged_in_training() -> None:
    """At cutoff 120 the visible 21-day run is implausible and is masked in training."""
    panel = _panel()
    fold = Fold("test_x", "test", 120)
    train, test = split_fold(panel, fold)
    masks = fold_masks(train, test, fold, CONFIG)
    assert _days(train, masks.train_probable_stockout, "fast") == list(range(RUN[0], 121))


def test_test_days_use_full_history_flags_for_scoring() -> None:
    """Test-window masks come from the full-history flags (used for scoring only)."""
    panel = _panel()
    fold = Fold("test_x", "test", 105)
    train, test = split_fold(panel, fold)
    masks = fold_masks(train, test, fold, CONFIG)
    assert np.array_equal(masks.test_unavailable, test["is_unavailable"].to_numpy())
    assert _days(test, masks.test_unavailable, "fast") == list(range(106, RUN[1] + 1))


def test_training_masks_do_not_depend_on_future_days() -> None:
    """Leakage guard: rewriting everything after the cutoff leaves training masks identical."""
    panel = _panel()
    fold = Fold("test_x", "test", 110)
    train, test = split_fold(panel, fold)
    changed = panel.copy()
    changed.loc[changed["d_num"] > 110, "sales"] = 0
    changed = add_availability_flags(changed.drop(columns=["is_unavailable"]), CONFIG)
    train_changed, test_changed = split_fold(changed, fold)
    first = fold_masks(train, test, fold, CONFIG)
    second = fold_masks(train_changed, test_changed, fold, CONFIG)
    assert np.array_equal(first.train_unavailable, second.train_unavailable)


def test_history_frame_hides_flags_and_masks_target() -> None:
    """Forecasters get `target` (missing on masked days) and never any flag column."""
    panel = _panel()
    fold = Fold("test_x", "test", 125)
    train, test = split_fold(panel, fold)
    masks = fold_masks(train, test, fold, CONFIG)
    history = history_frame(train, masks)
    assert "sales" not in history.columns
    assert_no_flag_columns(history, "history")
    assert np.array_equal(history["target"].isna().to_numpy(), masks.train_unavailable)


def test_flag_columns_are_rejected() -> None:
    """Passing a frame that still has a flag column raises a leakage error."""
    with pytest.raises(LeakageError, match="is_probable_stockout"):
        assert_no_flag_columns(pd.DataFrame({"is_probable_stockout": [True]}), "features")


def test_training_flags_refuse_future_rows() -> None:
    """Recomputing flags on a frame that extends past the cutoff is refused."""
    with pytest.raises(LeakageError):
        training_flags(_panel(), Fold("test_x", "test", 50), CONFIG)
