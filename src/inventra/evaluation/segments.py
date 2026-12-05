"""Demand segments (SBC: smooth, erratic, intermittent, lumpy) per fold and for description.

Per-fold segments use ONLY days `1 .. cutoff_day` of that fold, the same information a model
has at that forecast origin, so grouping results by segment cannot leak future demand. The
statistics are the Step 1 profiling statistics (`inventra.data.profiling`): ADI, CV² of the
non-zero sizes, and the Syntetos-Boylan pattern ("insufficient" below two sales).

`descriptive_segments` classifies each series on its FULL history. It exists for describing the
dataset only and must never be used as training-time information in a backtest fold.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from inventra.data.profiling import PATTERNS, profile_values
from inventra.evaluation.splits import Fold

SEGMENT_COLUMNS: tuple[str, ...] = ("id", "adi", "cv2", "segment")
FOLD_SEGMENT_COLUMNS: tuple[str, ...] = ("id", "fold", "cutoff_day", "adi", "cv2", "segment")


def sales_matrix(panel: pd.DataFrame) -> tuple[NDArray[np.str_], NDArray[np.float64]]:
    """Return (ids, sales) with sales shaped (series, day), day 1 in column 0.

    Requires every series to cover the same contiguous days starting at day 1. Missing days in
    imported datasets are NaN and are excluded by the profiler.
    """
    ordered = panel.sort_values(["id", "d_num"], kind="stable")
    ids = ordered["id"].astype("str").to_numpy()
    days = ordered["d_num"].to_numpy()
    unique_ids = pd.unique(ids)
    n_series = len(unique_ids)
    if n_series == 0:
        return np.array([], dtype=str), np.zeros((0, 0), dtype=np.float64)
    n_days, remainder = divmod(len(ordered), n_series)
    expected = np.tile(np.arange(1, n_days + 1), n_series)
    if remainder or not np.array_equal(days, expected):
        raise ValueError("panel must cover days 1..N for every series with no gaps")
    sales = ordered["sales"].to_numpy(dtype=np.float64).reshape(n_series, n_days)
    return unique_ids.astype(str), sales


def segments_at_cutoff(panel: pd.DataFrame, cutoff_day: int) -> pd.DataFrame:
    """Classify every series using days `1 .. cutoff_day` only."""
    ids, sales = sales_matrix(panel)
    profile = profile_values(sales, cutoff_day)
    out = pd.DataFrame({"id": ids, "cutoff_day": np.int16(cutoff_day)})
    out["first_sale_day"] = profile["first_sale_day"].to_numpy()
    out["n_nonzero"] = profile["n_nonzero"].to_numpy()
    out["adi"] = profile["adi"].to_numpy()
    out["cv2"] = profile["cv2"].to_numpy()
    out["segment"] = pd.Categorical(profile["pattern"].astype("str"), categories=list(PATTERNS))
    return out


def fold_segments(panel: pd.DataFrame, folds: Sequence[Fold]) -> pd.DataFrame:
    """Per-fold segments for every fold, with columns `FOLD_SEGMENT_COLUMNS`."""
    parts = []
    for fold in folds:
        segments = segments_at_cutoff(panel, fold.cutoff_day)
        segments.insert(1, "fold", fold.name)
        parts.append(segments[list(FOLD_SEGMENT_COLUMNS)])
    if not parts:
        empty = pd.DataFrame({name: pd.Series(dtype="object") for name in FOLD_SEGMENT_COLUMNS})
        return empty
    return pd.concat(parts, ignore_index=True)


def descriptive_segments(panel: pd.DataFrame) -> pd.DataFrame:
    """Full-history segments for dataset description only (never for backtest training)."""
    _, sales = sales_matrix(panel)
    full = segments_at_cutoff(panel, sales.shape[1])
    return full[list(SEGMENT_COLUMNS)]
