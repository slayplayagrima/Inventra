"""Tests for the leakage-safe feature builder."""

import numpy as np
import pandas as pd
import pytest

from conftest import TinyM5
from inventra.data.profiling import profile_values
from inventra.evaluation.masks import fold_masks, history_frame
from inventra.evaluation.splits import Fold, split_fold
from inventra.features.builder import (
    FeatureSchema,
    build_rows,
    calendar_from,
    feature_names,
    make_schema,
    series_arrays,
)

FOLD = Fold("test_x", "test", 112)
ORIGINS = [56, 70, 84]
H = 28


@pytest.fixture
def history(tiny_panel: pd.DataFrame, tiny_m5: TinyM5) -> pd.DataFrame:
    """The forecaster history (raw observed sales plus masked target) at cutoff 112."""
    train, test = split_fold(tiny_panel, FOLD)
    return history_frame(train, fold_masks(train, test, FOLD, tiny_m5.config))


def _build(
    history: pd.DataFrame, origins: list[int] = ORIGINS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    arrays = series_arrays(history)
    calendar = calendar_from([history])
    return build_rows(arrays, calendar, origins, H, make_schema(arrays, calendar))


def _origin_rows(features: pd.DataFrame, meta: pd.DataFrame, origin: int) -> pd.DataFrame:
    return features[(meta["origin"] == origin).to_numpy()].reset_index(drop=True)


def test_shape_columns_and_no_item_id(history: pd.DataFrame) -> None:
    """One float32 row per series x origin x horizon, in schema order, with no item id."""
    features, meta = _build(history)
    n_series = history["id"].nunique()
    assert len(features) == n_series * len(ORIGINS) * H == len(meta)
    assert list(features.columns) == feature_names()
    assert "item_id" not in features.columns
    assert set(features.dtypes) == {np.dtype("float32")}


def test_features_ignore_everything_after_the_origin(history: pd.DataFrame) -> None:
    """Leakage guard: rewriting sales, targets and prices after an origin changes no feature."""
    origin = 70
    first, _ = _build(history, [origin])
    changed = history.copy()
    after = changed["d_num"] > origin
    changed.loc[after, "observed_sales"] = 99.0
    changed.loc[after, "target"] = 99.0
    changed.loc[after, "sell_price"] = 123.0
    second, _ = _build(changed, [origin])
    pd.testing.assert_frame_equal(first, second)


def test_masks_never_change_features(history: pd.DataFrame) -> None:
    """Masking only affects the training target, never the features."""
    features, meta = _build(history)
    unmasked = history.assign(target=history["observed_sales"])
    features2, meta2 = _build(unmasked)
    pd.testing.assert_frame_equal(features, features2)
    assert meta["target"].isna().sum() >= meta2["target"].isna().sum()


def test_lags_and_rolling_means_by_hand(history: pd.DataFrame, tiny_m5: TinyM5) -> None:
    """lag_1 is the origin day, mean_7 averages days o-6..o, and same-weekday lags look back."""
    origin = 70
    features, meta = _build(history, [origin])
    series = tiny_m5.kinds["smooth"]
    sales = history[history["id"].astype(str) == series].set_index("d_num")["observed_sales"]
    rows = features[(meta["id"] == series).to_numpy()].reset_index(drop=True)
    assert rows.loc[0, "lag_1"] == sales[origin]
    assert rows.loc[0, "lag_7"] == sales[origin - 6]
    assert rows.loc[0, "mean_7"] == pytest.approx(sales.loc[origin - 6 : origin].mean())
    for h in (1, 7, 8, 28):
        expected = sales[origin + h - 7 * int(np.ceil(h / 7))]
        assert rows.loc[h - 1, "same_wday_1"] == expected
        assert origin + h - 7 * int(np.ceil(h / 7)) <= origin


def test_intermittency_stats_match_profiling(history: pd.DataFrame) -> None:
    """ADI and CV2 at an origin equal the Step 1 profiler on days 1..origin."""
    origin = 84
    features, meta = _build(history, [origin])
    arrays = series_arrays(history)
    profile = profile_values(arrays.sales[:, :origin].astype(np.int16), origin)
    first_h = (meta["h"] == 1).to_numpy()
    np.testing.assert_allclose(features.loc[first_h, "adi"], profile["adi"], rtol=1e-5)
    np.testing.assert_allclose(features.loc[first_h, "cv2"], profile["cv2"], rtol=1e-4)


def test_price_is_the_last_observed_price(history: pd.DataFrame, tiny_m5: TinyM5) -> None:
    """The price feature is the latest non-missing price on or before the origin."""
    origin = 70
    features, meta = _build(history, [origin])
    series = tiny_m5.kinds["missing_price"]
    prices = history[history["id"].astype(str) == series].set_index("d_num")["sell_price"]
    expected = prices.loc[:origin].dropna().iloc[-1]
    rows = features[(meta["id"] == series).to_numpy()]
    assert np.allclose(rows["price"], expected)


def test_flag_columns_and_bad_origins_are_refused(history: pd.DataFrame) -> None:
    """Availability flags cannot reach the builder, and origins must be inside the history."""
    with pytest.raises(ValueError, match="availability flags"):
        series_arrays(history.assign(is_probable_stockout=False))
    arrays = series_arrays(history)
    calendar = calendar_from([history])
    with pytest.raises(ValueError, match="within the history"):
        build_rows(arrays, calendar, [arrays.n_days + 1], H, make_schema(arrays, calendar))


def test_schema_round_trip(history: pd.DataFrame) -> None:
    """A schema survives JSON serialisation unchanged."""
    arrays = series_arrays(history)
    schema = make_schema(arrays, calendar_from([history]))
    assert FeatureSchema.from_json(schema.to_json()) == schema
