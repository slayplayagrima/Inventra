"""Tests for the inventory study's matched-inventory comparison and its guards."""

import numpy as np
import pandas as pd
import pytest

from conftest import TinyM5
from inventra.inventory.study import compare_matched, run_study


def _blocks(gain: float, seed: int = 0) -> pd.DataFrame:
    """Two policy families on the same stock levels; the candidate fills `gain` more."""
    rng = np.random.default_rng(seed)
    rows = []
    for policy, model, settings, shift in (
        ("order-up-to", "kalman_ll_s7", (0.8, 0.9, 0.95, 0.98), gain),
        ("retailer rule", "-", (1.0, 1.25, 1.5, 2.0), 0.0),
    ):
        for k, setting in enumerate(settings, start=1):
            for fold in range(6):
                for i in range(30):
                    fill = min(0.5 + 0.08 * k + shift + rng.normal(0, 0.01), 1.0)
                    rows.append(
                        {
                            "policy": policy,
                            "model": model,
                            "lead": 7,
                            "setting": setting,
                            "fold": f"test_{fold}",
                            "id": f"s{i}",
                            "segment": "smooth",
                            "demand": 100.0,
                            "sold": 100.0 * fill,
                            "stock_days": 28.0 * k,
                            "days": 28.0,
                        }
                    )
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    ("gain", "expected"), [(0.05, "better"), (-0.05, "worse"), (0.0, "no clear difference")]
)
def test_matched_inventory_verdicts(gain: float, expected: str) -> None:
    """Higher fill at the same stock is 'better'; lower is 'worse'; equal gives no verdict."""
    result = compare_matched(
        _blocks(gain), ("order-up-to", "kalman_ll_s7"), ("retailer rule", "-"), 7, "all", 300, 1
    )
    assert result["verdict"] == expected
    assert result["matched_points"] == 4
    assert result["fill_rate_gain"] == pytest.approx(gain, abs=0.01)


def test_no_extrapolation_outside_the_curve() -> None:
    """Reference stock levels outside the candidate's range are not compared."""
    blocks = _blocks(0.05)
    shifted = blocks["policy"] == "retailer rule"
    blocks.loc[shifted, "stock_days"] *= 3
    result = compare_matched(
        blocks, ("order-up-to", "kalman_ll_s7"), ("retailer rule", "-"), 7, "all", 50, 1
    )
    assert result["matched_points"] == 1


def test_study_needs_tuning_folds(tiny_panel: pd.DataFrame, tiny_m5: TinyM5) -> None:
    """Calibration needs tuning folds, so the study refuses short panels."""
    with pytest.raises(ValueError, match="tuning folds"):
        run_study(tiny_panel, tiny_m5.config, n_boot=10)
