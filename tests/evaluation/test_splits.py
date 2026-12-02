"""Tests for rolling-origin folds and the training-window leakage guard."""

import pandas as pd
import pytest

from inventra.evaluation.splits import Fold, LeakageError, assert_no_leakage, make_folds, split_fold


def test_default_folds_match_the_agreed_origins() -> None:
    """With 1,941 days the folds are exactly the agreed tuning and test cutoffs."""
    folds = make_folds(1941)
    tune = [fold.cutoff_day for fold in folds if fold.kind == "tune"]
    test = [fold.cutoff_day for fold in folds if fold.kind == "test"]
    assert tune == [1689, 1717, 1745]
    assert test == [1773, 1801, 1829, 1857, 1885, 1913]
    assert folds[-1].test_end == 1941
    assert all(fold.horizon == 28 for fold in folds)
    assert [fold.name for fold in folds][:4] == ["tune_1", "tune_2", "tune_3", "test_1"]


def test_tuning_windows_never_overlap_test_windows() -> None:
    """Every tuning test window ends on or before the first test cutoff."""
    folds = make_folds(1941)
    first_test = min(fold.cutoff_day for fold in folds if fold.kind == "test")
    assert all(fold.test_end <= first_test for fold in folds if fold.kind == "tune")


def test_short_data_drops_folds_without_enough_training() -> None:
    """On 140 days only folds with at least 28 training days survive."""
    folds = make_folds(140)
    assert [(fold.kind, fold.cutoff_day) for fold in folds] == [
        ("test", 28),
        ("test", 56),
        ("test", 84),
        ("test", 112),
    ]


def _panel(n_series: int = 2, n_days: int = 60) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [f"s{i}" for i in range(n_series) for _ in range(n_days)],
            "d_num": list(range(1, n_days + 1)) * n_series,
            "sales": 1,
        }
    )


def test_split_fold_respects_cutoff_and_horizon() -> None:
    """Training ends exactly at the cutoff; the test window is the next `horizon` days."""
    fold = Fold("test_1", "test", 30, horizon=14)
    train, test = split_fold(_panel(), fold)
    assert int(train["d_num"].max()) == 30
    assert sorted(test["d_num"].unique().tolist()) == list(range(31, 45))
    assert len(test) == 2 * 14


def test_leakage_guard_raises() -> None:
    """A frame holding a day after the cutoff is rejected."""
    fold = Fold("test_1", "test", 30)
    with pytest.raises(LeakageError, match="after cutoff 30"):
        assert_no_leakage(_panel(), fold)


def test_split_requires_full_test_window() -> None:
    """A fold whose test window runs past the data is an error, not a silent truncation."""
    with pytest.raises(ValueError, match="ends before"):
        split_fold(_panel(n_days=40), Fold("test_1", "test", 30, horizon=28))
