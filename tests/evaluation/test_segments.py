"""Tests for per-fold and descriptive demand segments."""

import numpy as np
import pandas as pd
import pytest

from inventra.evaluation.segments import (
    FOLD_SEGMENT_COLUMNS,
    descriptive_segments,
    fold_segments,
    sales_matrix,
    segments_at_cutoff,
)
from inventra.evaluation.splits import Fold


def _panel(rows: dict[str, list[int]]) -> pd.DataFrame:
    n_days = len(next(iter(rows.values())))
    return pd.DataFrame(
        {
            "id": np.repeat(list(rows), n_days),
            "d_num": np.tile(np.arange(1, n_days + 1), len(rows)),
            "sales": np.concatenate([np.array(values) for values in rows.values()]),
        }
    )


def test_segments_ignore_days_after_the_cutoff() -> None:
    """Leakage guard: changing every day after the cutoff leaves the segments unchanged."""
    rng = np.random.default_rng(1)
    rows = {f"s{i}": rng.poisson(1.0, 80).tolist() for i in range(6)}
    panel = _panel(rows)
    before = segments_at_cutoff(panel, 50)
    changed = panel.copy()
    changed.loc[changed["d_num"] > 50, "sales"] = 25
    after = segments_at_cutoff(changed, 50)
    pd.testing.assert_frame_equal(before, after)


def test_late_launch_is_insufficient_early_but_classified_on_full_history() -> None:
    """A series that starts selling after a cutoff is 'insufficient' in that fold only."""
    panel = _panel({"steady": [5] * 60, "late": [0] * 40 + [3] * 20})
    early = segments_at_cutoff(panel, 30).set_index("id")["segment"]
    full = descriptive_segments(panel).set_index("id")["segment"]
    assert early["late"] == "insufficient"
    assert full["late"] == "smooth"
    assert early["steady"] == full["steady"] == "smooth"


def test_fold_segments_have_agreed_columns_and_one_row_per_series_per_fold() -> None:
    """The per-fold table has the agreed columns and the fold's own cutoff."""
    panel = _panel({"a": [1, 0, 2, 0] * 15, "b": [4] * 60})
    folds = [Fold("test_1", "test", 20, 10), Fold("test_2", "test", 30, 10)]
    table = fold_segments(panel, folds)
    assert tuple(table.columns) == FOLD_SEGMENT_COLUMNS
    assert len(table) == 4
    assert table.groupby("fold")["cutoff_day"].first().to_dict() == {"test_1": 20, "test_2": 30}


def test_descriptive_segments_columns() -> None:
    """The descriptive table holds exactly id, ADI, CV² and segment."""
    table = descriptive_segments(_panel({"a": [2, 0] * 10}))
    assert list(table.columns) == ["id", "adi", "cv2", "segment"]
    assert table.loc[0, "adi"] == pytest.approx(2.0)


def test_sales_matrix_rejects_gaps() -> None:
    """Segments need complete day ranges; a missing day is an error."""
    panel = _panel({"a": [1] * 10}).drop(index=4)
    with pytest.raises(ValueError, match="no gaps"):
        sales_matrix(panel)
