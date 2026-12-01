"""Tests for SBC demand-pattern profiling, including leakage past `profile_end_day`."""

import numpy as np
import pytest

from inventra.data.profiling import classify, profile_values


def _profile_one(series: list[int], end: int) -> dict[str, object]:
    frame = profile_values(np.array([series], dtype=np.int16), end)
    return frame.iloc[0].to_dict()


def test_hand_made_series_land_in_expected_patterns() -> None:
    """Each textbook series is classified as its SBC pattern."""
    days = 60
    smooth = [5] * days
    erratic = [1, 1, 30] * (days // 3)
    intermittent = [2, 0, 0] * (days // 3)
    lumpy = [1, 0, 0, 25, 0, 0] * (days // 6)
    frame = profile_values(np.array([smooth, erratic, intermittent, lumpy], dtype=np.int16), days)
    assert frame["pattern"].astype(str).tolist() == ["smooth", "erratic", "intermittent", "lumpy"]


def test_profile_statistics_are_correct() -> None:
    """ADI counts days from the first sale; CV² uses the non-zero sizes only."""
    profile = _profile_one([0, 0, 2, 0, 4, 0], end=6)
    assert profile["first_sale_day"] == 3
    assert profile["n_nonzero"] == 2
    assert profile["adi"] == pytest.approx(4 / 2)
    assert profile["cv2"] == pytest.approx(1.0 / 9.0)
    assert profile["mean_sales"] == pytest.approx(6 / 4)


def test_days_after_profile_end_do_not_change_profile() -> None:
    """Leakage guard: changing every value after `profile_end_day` leaves profiles identical."""
    rng = np.random.default_rng(3)
    values = rng.poisson(1.5, size=(20, 100)).astype(np.int16)
    changed = values.copy()
    changed[:, 70:] = rng.poisson(9.0, size=(20, 30))
    before = profile_values(values, 70)
    after = profile_values(changed, 70)
    assert before.equals(after)


def test_insufficient_series() -> None:
    """Fewer than two sales in the window gives "insufficient" with no ADI or CV²."""
    never = _profile_one([0] * 10, end=10)
    once = _profile_one([0, 0, 3, 0, 0, 0, 0, 0, 0, 0], end=10)
    late = _profile_one([0] * 8 + [4, 4], end=8)
    for profile in (never, once, late):
        assert profile["pattern"] == "insufficient"
        assert np.isnan(profile["adi"])
    assert never["first_sale_day"] is None or str(never["first_sale_day"]) == "<NA>"
    assert once["first_sale_day"] == 3


def test_classify_boundaries() -> None:
    """The cut-offs are inclusive on the 'high' side, matching ADI >= 1.32 and CV² >= 0.49."""
    adi = np.array([1.31, 1.32, 1.0, 2.0])
    cv2 = np.array([0.1, 0.1, 0.49, 0.49])
    assert classify(adi, cv2).tolist() == ["smooth", "intermittent", "erratic", "lumpy"]


def test_profile_end_day_out_of_range() -> None:
    """Asking for more days than exist is an error, not a silent truncation."""
    with pytest.raises(ValueError, match="profile_end_day"):
        profile_values(np.zeros((2, 5), dtype=np.int16), 6)
