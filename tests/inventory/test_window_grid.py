"""The window grid: interpolating q between anchors, and when interpolation counts as validated.

The window frames below are typed by hand. With F = 0 the standardised error is e = A, so each
calibrated q is a quantile of the typed actuals and each coverage is a count of them.
"""

import json

import numpy as np
import pandas as pd
import pytest

from inventra.inventory import leadtime as lt
from inventra.inventory import windows

RULE = windows.Rule(tol_overall=0.1, tol_segment=0.1, check_alphas=(0.8,))


def test_q_is_linear_between_anchors_and_never_extrapolated() -> None:
    anchors = {7: 1.0, 14: 2.4, 21: 3.1}
    assert lt.interpolate_quantile(anchors, 7) == 1.0
    assert lt.interpolate_quantile(anchors, 10) == pytest.approx(1.0 + 3 / 7 * 1.4)
    assert lt.interpolate_quantile(anchors, 14) == 2.4
    assert lt.interpolate_quantile(anchors, 20) == pytest.approx(2.4 + 6 / 7 * 0.7)
    assert lt.interpolate_quantile(anchors, 6) is None
    assert lt.interpolate_quantile(anchors, 22) is None


def _frame(kind: str, window: int, actuals: list[float], segment: str = "smooth") -> pd.DataFrame:
    n = len(actuals)
    return pd.DataFrame(
        {
            "model": "m",
            "fold": [f"{kind}_{i % 2}" for i in range(n)],
            "kind": kind,
            "id": [f"s{i}" for i in range(n)],
            "segment": segment,
            "offset": 0,
            "window": window,
            "start_day": 1,
            "end_day": 10 if kind == "tune" else 50,
            "forecast": 0.0,
            "actual": actuals,
            "has_stockout": False,
        }
    )


# ten typed actuals: the 0.8 quantile (linear interpolation) is 7.2
TEN = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]


def _calibrate(test_held_out: list[float]) -> windows.WindowCalibration:
    tune = pd.concat([_frame("tune", w, TEN) for w in (7, 14)], ignore_index=True)
    test = pd.concat(
        [_frame("test", 7, TEN), _frame("test", 14, TEN), _frame("test", 10, test_held_out)],
        ignore_index=True,
    )
    return windows.window_calibration(
        tune, test, (0.8, 0.5), RULE, 20, anchors=(7, 14), held_out=(10,)
    )


def test_interpolated_windows_are_validated_only_when_the_held_out_window_passes() -> None:
    passing = _calibrate(TEN)  # 8 of 10 at or below q = 7.2: coverage 0.8
    at_08 = passing.entries["service_level"] == 0.8
    entries = passing.entries[at_08].set_index(["segment", "window_days"])
    assert set(passing.entries["window_days"]) == set(range(7, 15))
    assert entries.loc[("smooth", 7), "kind"] == "anchor"
    assert entries.loc[("smooth", 10), "kind"] == "interpolated"
    assert entries.loc[("smooth", 10), "error_quantile"] == pytest.approx(7.2)
    assert set(entries["status"]) == {"validated"}
    # an unchecked service level is never validated
    assert set(passing.entries.loc[~at_08, "status"]) == {"not_checked"}

    failing = _calibrate([9.0] * 10)  # every actual above q: coverage 0 at W = 10
    status = failing.entries[failing.entries["service_level"] == 0.8].set_index(
        ["segment", "window_days"]
    )["status"]
    assert status[("smooth", 7)] == "validated"  # the anchors still pass on their own
    assert status[("smooth", 14)] == "validated"
    assert status[("smooth", 11)] == "not_validated"
    reasons = failing.entries.set_index(["segment", "window_days", "service_level"]).loc[
        ("smooth", 11, 0.8), "reasons"
    ]
    assert "held-out W=10 did not pass" in reasons


def test_gates_and_extra_reasons_fail_a_check() -> None:
    tune = pd.concat([_frame("tune", w, TEN) for w in (7, 14)], ignore_index=True)
    test = pd.concat([_frame("test", w, TEN) for w in (7, 14)], ignore_index=True)
    gated = windows.Rule(0.1, 0.1, (0.8,), min_windows=11, min_origins=3)
    result = windows.window_calibration(
        tune,
        test,
        (0.8,),
        gated,
        20,
        anchors=(7, 14),
        held_out=(),
        extra_reasons={("m", "smooth", 7): ["window MAE 1.0 not below naive 0.5"]},
    )
    checks = result.checks.set_index(["segment", "window"])
    reasons = checks.loc[("smooth", 7), "reasons"]
    assert "10 test windows, fewer than 11" in reasons
    assert "2 calibration origins, fewer than 3" in reasons
    assert "2 test origins, fewer than 3" in reasons
    assert "window MAE 1.0 not below naive 0.5" in reasons
    assert not checks["passed"].any()
    assert set(result.entries["status"]) == {"not_validated"}


def test_a_segment_missing_an_anchor_uses_the_pooled_entries() -> None:
    tune = pd.concat(
        [
            _frame("tune", 7, TEN),
            _frame("tune", 14, TEN),
            _frame("tune", 7, TEN, segment="lumpy"),  # lumpy has no W = 14 calibration
        ],
        ignore_index=True,
    )
    test = pd.concat([_frame("test", w, TEN) for w in (7, 14)], ignore_index=True)
    result = windows.window_calibration(tune, test, (0.8,), RULE, 20, anchors=(7, 14), held_out=())
    assert set(result.entries["segment"]) == {"all", "smooth"}


def test_the_format_2_export_lists_windows_and_checks() -> None:
    result = _calibrate(TEN)
    payload = windows.export(result, "hash", "test", "test scope")
    assert payload["format_version"] == 2
    assert payload["windows"]["anchors"] == [7, 14]
    first = payload["entries"][0]
    assert first["window_days"] == first["lead_time_days"] + first["review_days"]
    assert {e["kind"] for e in payload["entries"]} == {"anchor", "interpolated"}
    json.dumps(payload)  # JSON-ready: no numpy values or NaN
    assert all(
        not (isinstance(v, float) and np.isnan(v)) for c in payload["checks"] for v in c.values()
    )
