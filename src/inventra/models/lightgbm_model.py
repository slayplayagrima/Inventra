"""Global LightGBM forecaster: direct multi-horizon, Tweedie point model plus quantile models.

**Training for a cutoff T** (the last training day):

- Origins are weekly: o_k = T - 28 - 7k for k = 0..n_origins-1, so every target is on or
  before T. Rows whose target day is masked (`target` missing) are dropped. Features come only
  from raw recorded sales on or before each origin (`inventra.features.builder`).
- **Early stopping:** stage 1 trains on origins whose targets end by T - 28 (o <= T - 56) and
  validates on the single origin o_0 = T - 28, whose targets are the final 28 training days.
  Stage 2 refits on all origins with the best number of rounds. No test day is used.
- One Tweedie model gives the point forecast. One quantile model per requested p gives the
  daily quantiles, which are sorted so they never cross and clipped at 0.

**Prediction** uses the single origin T, for horizons 1..28.

The daily quantile bands are forecasts of single-day demand. They are **not inventory-ready**:
lead-time aggregation and calibration are validated in the inventory step, not here.

**Save/load:** each model directory holds `point.txt`, one `q<p>.txt` per quantile,
`schema.json` (feature order and category vocabularies) and `metadata.json`. Loading checks the
schema against the current feature definition and refuses on any mismatch.
"""

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from inventra.evaluation.backtest import FoldContext, quantile_column
from inventra.features.builder import (
    FeatureSchema,
    build_rows,
    calendar_from,
    feature_names,
    make_schema,
    series_arrays,
)

HORIZON = 28
N_ORIGINS = 52
ORIGIN_STEP = 7
QUANTILES6: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.9, 0.95)


@dataclass(frozen=True)
class LGBMConfig:
    """Hyperparameters. Only num_leaves and min_data_in_leaf are tuned."""

    num_leaves: int = 31
    min_data_in_leaf: int = 100
    learning_rate: float = 0.05
    max_rounds: int = 1000
    early_stopping_rounds: int = 50
    tweedie_variance_power: float = 1.2
    feature_fraction: float = 0.8
    bagging_fraction: float = 0.8
    bagging_freq: int = 1
    seed: int = 42
    num_threads: int = 8

    def params(self, objective: str, alpha: float | None = None) -> dict[str, Any]:
        """LightGBM parameter dictionary for one objective."""
        out: dict[str, Any] = {
            "objective": objective,
            "num_leaves": self.num_leaves,
            "min_data_in_leaf": self.min_data_in_leaf,
            "learning_rate": self.learning_rate,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": self.bagging_fraction,
            "bagging_freq": self.bagging_freq,
            "seed": self.seed,
            "deterministic": True,
            "force_row_wise": True,
            "num_threads": self.num_threads,
            "verbose": -1,
        }
        if objective == "tweedie":
            out["tweedie_variance_power"] = self.tweedie_variance_power
            out["metric"] = "tweedie"
        else:
            out["alpha"] = alpha
            out["metric"] = "quantile"
        return out


def training_origins(cutoff: int, n_origins: int = N_ORIGINS, horizon: int = HORIZON) -> list[int]:
    """Weekly origins whose targets all fall on or before `cutoff`, newest first."""
    origins = [cutoff - horizon - ORIGIN_STEP * k for k in range(n_origins)]
    return [o for o in origins if o >= horizon]


@dataclass
class TrainedModel:
    """A trained point model plus quantile models, with schema and metadata."""

    schema: FeatureSchema
    config: LGBMConfig
    point: lgb.Booster
    quantile_models: dict[float, lgb.Booster]
    metadata: dict[str, Any] = field(default_factory=dict)

    def predict(
        self, history: pd.DataFrame, future: pd.DataFrame, quantiles: Sequence[float]
    ) -> pd.DataFrame:
        """Forecast days cutoff+1..cutoff+H for every series in `history`."""
        missing = [p for p in quantiles if p not in self.quantile_models]
        if missing:
            raise ValueError(f"model has no quantile models for {missing}")
        arrays = series_arrays(history)
        calendar = calendar_from([history, future])
        days = np.sort(future["d_num"].unique())
        cutoff = arrays.n_days
        if not np.array_equal(days, np.arange(cutoff + 1, cutoff + len(days) + 1)):
            raise ValueError("future days must directly follow the history")
        features, meta = build_rows(arrays, calendar, [cutoff], len(days), self.schema)
        out = meta[["id"]].copy()
        out["d_num"] = meta["target_day"].astype(np.int16)
        out["point"] = np.clip(self.point.predict(features), 0.0, None)
        if quantiles:
            raw = np.column_stack([self.quantile_models[p].predict(features) for p in quantiles])
            order = np.argsort(quantiles)
            ranked = np.sort(raw[:, order], axis=1)
            for column, index in enumerate(order):
                out[quantile_column(quantiles[index])] = np.clip(ranked[:, column], 0.0, None)
        return out

    def save(self, directory: Path) -> None:
        """Write models, schema and metadata to `directory`."""
        directory.mkdir(parents=True, exist_ok=True)
        self.point.save_model(str(directory / "point.txt"))
        for p, booster in self.quantile_models.items():
            booster.save_model(str(directory / f"{quantile_column(p)}.txt"))
        (directory / "schema.json").write_text(self.schema.to_json() + "\n")
        meta = {
            **self.metadata,
            "config": asdict(self.config),
            "quantiles": sorted(self.quantile_models),
        }
        (directory / "metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, directory: Path) -> "TrainedModel":
        """Load a saved model, refusing if its feature schema differs from the current one."""
        schema = FeatureSchema.from_json((directory / "schema.json").read_text())
        if list(schema.features) != feature_names():
            raise ValueError("saved feature schema does not match the current feature builder")
        meta = json.loads((directory / "metadata.json").read_text())
        config = LGBMConfig(**meta.pop("config"))
        quantiles = [float(p) for p in meta.pop("quantiles")]
        point = lgb.Booster(model_file=str(directory / "point.txt"))
        models = {
            p: lgb.Booster(model_file=str(directory / f"{quantile_column(p)}.txt"))
            for p in quantiles
        }
        if point.feature_name() != list(schema.features):
            raise ValueError("saved model features do not match its schema")
        return cls(schema, config, point, models, meta)


def _fit(
    params: Mapping[str, Any],
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_valid: pd.DataFrame,
    y_valid: np.ndarray,
    x_all: pd.DataFrame,
    y_all: np.ndarray,
    config: LGBMConfig,
    categorical: Sequence[str],
) -> tuple[lgb.Booster, int]:
    train_set = lgb.Dataset(
        x_train, y_train, categorical_feature=list(categorical), free_raw_data=False
    )
    valid_set = lgb.Dataset(
        x_valid, y_valid, reference=train_set, categorical_feature=list(categorical)
    )
    stage1 = lgb.train(
        dict(params),
        train_set,
        num_boost_round=config.max_rounds,
        valid_sets=[valid_set],
        callbacks=[lgb.early_stopping(config.early_stopping_rounds, verbose=False)],
    )
    best = max(int(stage1.best_iteration or config.max_rounds), 1)
    full_set = lgb.Dataset(x_all, y_all, categorical_feature=list(categorical))
    return lgb.train(dict(params), full_set, num_boost_round=best), best


def train(
    history: pd.DataFrame,
    future: pd.DataFrame | None,
    config: LGBMConfig,
    quantiles: Sequence[float],
    n_origins: int = N_ORIGINS,
    horizon: int = HORIZON,
    metadata: Mapping[str, Any] | None = None,
) -> TrainedModel:
    """Train the point and quantile models for the cutoff at the end of `history`."""
    started = time.perf_counter()
    arrays = series_arrays(history)
    cutoff = arrays.n_days
    frames = [history] if future is None else [history, future]
    calendar = calendar_from(frames)
    schema = make_schema(arrays, calendar)
    origins = training_origins(cutoff, n_origins, horizon)
    if len(origins) < 2:
        raise ValueError("not enough history for a training and an early-stopping origin")
    features, meta = build_rows(arrays, calendar, origins, horizon, schema)
    if (meta["target_day"] > cutoff).any():
        raise ValueError("a training target lies after the cutoff")
    keep = meta["target"].notna().to_numpy()
    features, meta = features[keep].reset_index(drop=True), meta[keep].reset_index(drop=True)
    valid = (meta["origin"] == origins[0]).to_numpy()
    early = (meta["origin"] <= cutoff - 2 * horizon).to_numpy()
    y = meta["target"].to_numpy(dtype=np.float64)
    best_rounds: dict[str, int] = {}
    point, best_rounds["point"] = _fit(
        config.params("tweedie"),
        features[early],
        y[early],
        features[valid],
        y[valid],
        features,
        y,
        config,
        schema.categorical,
    )
    models: dict[float, lgb.Booster] = {}
    for p in quantiles:
        models[p], best_rounds[quantile_column(p)] = _fit(
            config.params("quantile", p),
            features[early],
            y[early],
            features[valid],
            y[valid],
            features,
            y,
            config,
            schema.categorical,
        )
    info = {
        **(dict(metadata) if metadata else {}),
        "cutoff_day": cutoff,
        "horizon": horizon,
        "n_origins": len(origins),
        "origins": [min(origins), max(origins)],
        "n_training_rows": len(y),
        "n_series": len(arrays.ids),
        "best_rounds": best_rounds,
        "lightgbm_version": lgb.__version__,
        "train_seconds": round(time.perf_counter() - started, 2),
        "not_inventory_ready": "quantile bands are daily forecasts; not validated safety stock",
    }
    return TrainedModel(schema, config, point, models, info)


@dataclass
class LightGBMForecaster:
    """Harness adapter: trains once per fold (cached) and predicts from the fold's cutoff."""

    name: str = "lightgbm"
    config: LGBMConfig = field(default_factory=LGBMConfig)
    n_origins: int = N_ORIGINS
    models: dict[str, TrainedModel] = field(default_factory=dict)

    def forecast(
        self,
        history: pd.DataFrame,
        future: pd.DataFrame,
        quantiles: Sequence[float],
        context: FoldContext,
    ) -> pd.DataFrame:
        """Train (or reuse) the fold model and forecast its test window."""
        key = context.fold.name
        if key not in self.models:
            self.models[key] = train(
                history,
                None,
                self.config,
                quantiles,
                self.n_origins,
                metadata={"fold": key},
            )
        return self.models[key].predict(history, future, quantiles)
