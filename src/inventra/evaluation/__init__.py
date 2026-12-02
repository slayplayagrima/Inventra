"""Leakage-safe rolling-origin backtesting: folds, segments, masks, metrics and the runner."""

from inventra.evaluation.splits import Fold, LeakageError, make_folds

__all__ = ["Fold", "LeakageError", "make_folds"]
