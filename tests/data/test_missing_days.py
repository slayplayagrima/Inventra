"""Missing days (NaN) are excluded, never treated as zero demand, by profiling and masking."""

import numpy as np
import pandas as pd

from inventra.config import PipelineConfig
from inventra.data.availability import add_availability_flags, probable_stockout_mask
from inventra.data.profiling import profile_values


def test_profiling_is_unchanged_for_complete_data_and_skips_missing_days() -> None:
    rng = np.random.default_rng(3)
    complete = rng.poisson(0.7, size=(20, 120)).astype(np.float64)
    as_int = profile_values(complete.astype(np.int16), 120)
    as_float = profile_values(complete, 120)
    pd.testing.assert_frame_equal(as_int, as_float)

    row = np.array([[0, 2, 0, 3, np.nan, np.nan, 0, 4]], dtype=np.float64)
    profile = profile_values(row, 8).iloc[0]
    # From the first sale (day 2) there are 7 days, 2 of them missing: 5 observed days.
    assert profile["first_sale_day"] == 2
    assert profile["n_nonzero"] == 3
    assert profile["mean_sales"] == (2 + 3 + 4) / 5
    assert profile["adi"] == 5 / 3


def test_missing_days_break_zero_runs_in_the_stockout_mask() -> None:
    sales = np.array([5.0] * 40 + [0.0] * 4 + [np.nan] * 3 + [0.0] * 4 + [5.0] * 10)
    unbroken = np.array([5.0] * 40 + [0.0] * 11 + [5.0] * 10)
    assert probable_stockout_mask(unbroken, 7, 28, 1e-3)[40:51].all()
    assert not probable_stockout_mask(sales, 7, 28, 1e-3).any()


def test_missing_days_are_unavailable_for_fitting() -> None:
    days = 30
    panel = pd.DataFrame(
        {
            "id": "s",
            "date": pd.date_range("2024-01-01", periods=days),
            "sales": [1.0] * 10 + [np.nan] * 5 + [1.0] * 15,
            "sell_price": 1.0,
        }
    )
    flags = add_availability_flags(panel, PipelineConfig())
    assert flags["is_unavailable"].to_numpy()[10:15].all()
    assert not flags["is_unavailable"].to_numpy()[15:].any()
