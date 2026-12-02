"""Rolling-origin folds and the leakage guards that protect them.

Every fold has a cutoff day c. Training data is days `1 .. c` and the test window is the next
`horizon` days, `c + 1 .. c + horizon`. Folds are anchored at the END of the data:

- test cutoffs are `n_days - horizon * k` for `k = n_test .. 1`;
- tuning cutoffs are `first_test_cutoff - horizon * k` for `k = n_tune .. 1`, so every tuning
  window ends on or before the first test cutoff and tuning never touches a test window.

With the M5 defaults (1,941 days, a 28-day horizon, 6 test folds and 3 tuning folds) this gives
the agreed origins: test cutoffs 1773, 1801, 1829, 1857, 1885 and 1913, and tuning cutoffs 1689,
1717 and 1745. Folds whose training window would be shorter than `min_train_days` are dropped,
which lets the same code run on small test datasets.
"""

from dataclasses import dataclass
from typing import Literal

import pandas as pd

HORIZON = 28
N_TEST_FOLDS = 6
N_TUNE_FOLDS = 3
MIN_TRAIN_DAYS = 28

FoldKind = Literal["tune", "test"]


class LeakageError(RuntimeError):
    """Data from after a fold's cutoff reached a place where only past data is allowed."""


@dataclass(frozen=True)
class Fold:
    """One rolling origin: train on days `1 .. cutoff_day`, test on the next `horizon` days."""

    name: str
    kind: FoldKind
    cutoff_day: int
    horizon: int = HORIZON

    @property
    def test_start(self) -> int:
        """First day of the test window."""
        return self.cutoff_day + 1

    @property
    def test_end(self) -> int:
        """Last day of the test window (inclusive)."""
        return self.cutoff_day + self.horizon


def make_folds(
    n_days: int,
    horizon: int = HORIZON,
    n_test: int = N_TEST_FOLDS,
    n_tune: int = N_TUNE_FOLDS,
    min_train_days: int = MIN_TRAIN_DAYS,
) -> list[Fold]:
    """Build tuning folds then test folds, in time order, for data covering days `1 .. n_days`."""
    if n_days < 1 or horizon < 1 or n_test < 1 or n_tune < 0 or min_train_days < 1:
        raise ValueError("n_days, horizon, n_test and min_train_days must be positive")
    first_test = n_days - horizon * n_test
    tune_cutoffs = [first_test - horizon * k for k in range(n_tune, 0, -1)]
    test_cutoffs = [n_days - horizon * k for k in range(n_test, 0, -1)]
    folds: list[Fold] = []
    for kind, cutoffs in (("tune", tune_cutoffs), ("test", test_cutoffs)):
        kept = [cutoff for cutoff in cutoffs if cutoff >= min_train_days]
        for index, cutoff in enumerate(kept, start=1):
            folds.append(Fold(f"{kind}_{index}", kind, cutoff, horizon))  # type: ignore[arg-type]
    return folds


def assert_no_leakage(frame: pd.DataFrame, fold: Fold, where: str = "training data") -> None:
    """Raise `LeakageError` if `frame` holds any day after the fold's cutoff."""
    if frame.empty:
        return
    last = int(frame["d_num"].max())
    if last > fold.cutoff_day:
        raise LeakageError(
            f"{where} for fold {fold.name} contains day {last}, after cutoff {fold.cutoff_day}"
        )


def split_fold(panel: pd.DataFrame, fold: Fold) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test) rows of `panel` for `fold`, both sorted by id then day.

    The panel must cover the whole test window. Training rows are checked to end at the cutoff.
    """
    days = panel["d_num"]
    if int(days.max()) < fold.test_end:
        raise ValueError(f"panel ends before fold {fold.name}'s test window ({fold.test_end})")
    train = panel.loc[days <= fold.cutoff_day].sort_values(["id", "d_num"], kind="stable")
    test = panel.loc[(days > fold.cutoff_day) & (days <= fold.test_end)].sort_values(
        ["id", "d_num"], kind="stable"
    )
    assert_no_leakage(train, fold)
    return train.reset_index(drop=True), test.reset_index(drop=True)
