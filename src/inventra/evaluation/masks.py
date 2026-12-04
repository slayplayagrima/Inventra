"""Per-fold availability masks.

The Step 1 panel carries availability flags computed on the FULL history. The stockout flag in
particular looks at whole zero runs, so on a training day near a cutoff it can depend on days
after the cutoff. This module therefore splits the job:

- **Training days:** flags are recomputed from the training window alone (days `1 .. cutoff`).
  A zero run that crosses the cutoff is judged only on the part before it.
- **Test days:** the full-history flags are used, ONLY to decide which actuals are scored.
  Forecasters never see them.

No flag is ever a forecasting feature: `history_frame` hands forecasters a `target` column
(sales, or missing on masked training days), `observed_sales` (raw recorded sales, used only
to build features) and no flag columns, and `assert_no_flag_columns`
guards every frame passed to a forecaster.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from inventra.config import PipelineConfig
from inventra.data.availability import add_availability_flags
from inventra.data.schemas import FLAG_COLUMNS
from inventra.evaluation.splits import Fold, LeakageError, assert_no_leakage


@dataclass(frozen=True)
class FoldMasks:
    """Boolean masks for one fold, aligned with the fold's train and test rows."""

    train_unavailable: NDArray[np.bool_]
    train_probable_stockout: NDArray[np.bool_]
    test_unavailable: NDArray[np.bool_]

    @property
    def train_stockout_rate(self) -> float:
        """Share of training rows flagged as probable stockouts by the per-fold recompute."""
        return (
            float(self.train_probable_stockout.mean()) if self.train_probable_stockout.size else 0.0
        )


def strip_flags(frame: pd.DataFrame) -> pd.DataFrame:
    """Return `frame` without any availability flag columns."""
    return frame.drop(columns=[name for name in FLAG_COLUMNS if name in frame.columns])


def assert_no_flag_columns(frame: pd.DataFrame, where: str) -> None:
    """Raise `LeakageError` if an availability flag column is present in `frame`."""
    present = [name for name in FLAG_COLUMNS if name in frame.columns]
    if present:
        raise LeakageError(f"{where} must not contain availability flags, found {present}")


def training_flags(train: pd.DataFrame, fold: Fold, config: PipelineConfig) -> pd.DataFrame:
    """Recompute availability flags using the training window only."""
    assert_no_leakage(train, fold)
    return add_availability_flags(strip_flags(train), config)


def fold_masks(
    train: pd.DataFrame, test: pd.DataFrame, fold: Fold, config: PipelineConfig
) -> FoldMasks:
    """Masks for one fold: recomputed on training days, full-history on test days."""
    if "is_unavailable" not in test.columns:
        raise ValueError("test rows need the full-history 'is_unavailable' flag for scoring")
    flagged = training_flags(train, fold, config)
    return FoldMasks(
        train_unavailable=flagged["is_unavailable"].to_numpy(dtype=bool),
        train_probable_stockout=flagged["is_probable_stockout"].to_numpy(dtype=bool),
        test_unavailable=test["is_unavailable"].to_numpy(dtype=bool),
    )


def history_frame(train: pd.DataFrame, masks: FoldMasks) -> pd.DataFrame:
    """Training rows as forecasters see them: no flags; `sales` becomes two columns.

    - `target`: float32 sales with masked days set to missing. Models that learn from demand
      levels use it, so masked days are skipped (or, for supervised models, dropped as targets).
    - `observed_sales`: the raw recorded sales up to the cutoff, unmasked. Feature builders use
      it, so every feature can be recomputed from what was recorded at any earlier origin, with
      no dependence on masks derived from later days.
    """
    history = strip_flags(train)
    raw = history["sales"].to_numpy(dtype=np.float32)
    target = raw.copy()
    target[masks.train_unavailable] = np.nan
    history = history.drop(columns=["sales"])
    history["target"] = target
    history["observed_sales"] = raw
    assert_no_flag_columns(history, "forecaster history")
    return history
