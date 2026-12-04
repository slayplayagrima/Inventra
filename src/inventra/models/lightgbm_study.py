"""The Step 5 LightGBM study, written to docs/results/lightgbm.md.

Protocol (fixed before any test fold is scored):

1. On the three **tuning folds only**:
   - tune Croston, SBA and TSB per segment (as in Step 3);
   - choose each segment's Kalman variant (as in Step 4);
   - score seasonal naive;
   - try 4 LightGBM configurations (num_leaves {31, 63} x min_data_in_leaf {100, 500}) and keep
     the one with the lowest overall mean per-series MASE;
   - per segment, the **strongest reference** is whichever of seasonal naive, the best
     Croston-family method and the selected Kalman variant has the lowest tuning MASE.
2. On the six **test folds**, every model is run once on the same six quantiles (0.05, 0.25,
   0.5, 0.75, 0.9, 0.95), the same origins and the same masks.
3. **Retention:** LightGBM earns retention in a segment only if it is "better" than that
   segment's strongest reference on every primary metric (paired bootstrap + majority-of-folds
   rule, `inventra.evaluation.comparison`). Elsewhere the strongest reference stays the default.

The quantile bands are daily forecasts and are **not inventory-ready**.
"""

import argparse
import json
import resource
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from inventra.config import PipelineConfig
from inventra.evaluation import comparison
from inventra.evaluation.backtest import (
    Forecaster,
    SeasonalNaiveForecaster,
    run_backtest,
    summarize,
)
from inventra.evaluation.splits import Fold, make_folds
from inventra.models import intermittent
from inventra.models.intermittent import series_mase
from inventra.models.kalman import VARIANTS, make_kalman
from inventra.models.kalman_study import SelectedKalman, _tune_intermittent, _tune_kalman
from inventra.models.lightgbm_model import (
    QUANTILES6,
    LGBMConfig,
    LightGBMForecaster,
    TrainedModel,
    train,
)

SEGMENTS = comparison.SEGMENTS
CONFIGS: tuple[LGBMConfig, ...] = tuple(
    LGBMConfig(num_leaves=leaves, min_data_in_leaf=leaf_min)
    for leaves in (31, 63)
    for leaf_min in (100, 500)
)


def _peak_rss_mib() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(peak / 2**20 if sys.platform == "darwin" else peak / 2**10)


def _segment_mase(predictions: pd.DataFrame) -> pd.DataFrame:
    per = series_mase(predictions)
    by_segment = per.groupby(["model", "segment"], observed=True)["mase"].mean().reset_index()
    overall = per.groupby("model")["mase"].mean().reset_index()
    overall.insert(1, "segment", "all")
    return pd.concat([by_segment, overall], ignore_index=True)


@dataclass
class LGBMStudy:
    """Everything the report needs."""

    summary: pd.DataFrame
    retention: pd.DataFrame
    tuning: pd.DataFrame
    chosen_config: LGBMConfig
    strongest: dict[str, tuple[str, float]]
    reference_mase: pd.DataFrame
    importance: pd.Series
    fold_models: dict[str, dict[str, Any]]
    timings: dict[str, float]
    peak_rss_mib: float
    fold_lines: list[str]


def run_study(
    panel: pd.DataFrame, config: PipelineConfig, n_boot: int = 2000, seed: int = 42
) -> LGBMStudy:
    """Run the pre-declared protocol."""
    timings: dict[str, float] = {}
    all_folds = make_folds(int(panel["d_num"].max()))
    tune_folds = [fold for fold in all_folds if fold.kind == "tune"]
    test_folds = [fold for fold in all_folds if fold.kind == "test"]
    if not tune_folds:
        raise ValueError("the study needs tuning folds; the panel is too short")

    start = time.perf_counter()
    tuned, best_croston = _tune_intermittent(panel, config, tune_folds)
    _, kalman_choice, kalman_fallback = _tune_kalman(panel, config, tune_folds)
    kalman_members = {v: make_kalman(v, "empirical") for v in VARIANTS}
    selected = SelectedKalman(
        "kalman_selected",
        kalman_members,
        {k: v for k, v in kalman_choice.items() if k != "all"},
        kalman_fallback,
    )
    reference_tuning = run_backtest(
        panel, [SeasonalNaiveForecaster(), selected], config, folds=tune_folds, quantiles=()
    )
    ref_mase = _segment_mase(reference_tuning.predictions)
    timings["reference tuning (s)"] = time.perf_counter() - start

    start = time.perf_counter()
    candidates = [LightGBMForecaster(name=f"lgbm_{i}", config=c) for i, c in enumerate(CONFIGS)]
    lgbm_tuning = run_backtest(panel, candidates, config, folds=tune_folds, quantiles=())
    tuning = _segment_mase(lgbm_tuning.predictions)
    overall = tuning[tuning["segment"] == "all"].set_index("model")["mase"]
    best_index = int(str(overall.idxmin()).split("_")[1])
    chosen = CONFIGS[best_index]
    tuning["num_leaves"] = tuning["model"].map(lambda m: CONFIGS[int(m.split("_")[1])].num_leaves)
    tuning["min_data_in_leaf"] = tuning["model"].map(
        lambda m: CONFIGS[int(m.split("_")[1])].min_data_in_leaf
    )
    timings["LightGBM tuning, 4 configs x 3 folds, point model only (s)"] = (
        time.perf_counter() - start
    )

    strongest: dict[str, tuple[str, float]] = {}
    for segment in ("all", *SEGMENTS):
        options: dict[str, float] = {}
        for name in ("seasonal_naive", "kalman_selected"):
            row = ref_mase[(ref_mase["model"] == name) & (ref_mase["segment"] == segment)]
            if not row.empty:
                options[name] = float(row["mase"].iloc[0])
        if segment in best_croston:
            options[best_croston[segment][0]] = best_croston[segment][1]
        name = min(options, key=lambda key: options[key])
        strongest[segment] = (name, options[name])
    reference_table = pd.DataFrame(
        [
            {"segment": seg, "reference": name, "tuning_mase": score}
            for seg, (name, score) in strongest.items()
        ]
    )

    start = time.perf_counter()
    lgbm = LightGBMForecaster(name="lightgbm", config=chosen)
    test_selected = SelectedKalman(
        "kalman_selected",
        {v: make_kalman(v, "empirical") for v in VARIANTS},
        {k: v for k, v in kalman_choice.items() if k != "all"},
        kalman_fallback,
    )
    forecasters: list[Forecaster] = [
        SeasonalNaiveForecaster(),
        *(intermittent.make_forecaster(m, tuned[m]) for m in intermittent.METHODS),
        test_selected,
        lgbm,
    ]
    result = run_backtest(panel, forecasters, config, folds=test_folds, quantiles=QUANTILES6)
    timings["test run, all models, 6 folds (s)"] = time.perf_counter() - start

    summary = summarize(result.scores)
    per = comparison.series_level(result.predictions, QUANTILES6)
    rows = []
    for segment in ("all", *SEGMENTS):
        reference = strongest[segment][0]
        for metric in comparison.PRIMARY_METRICS[segment]:
            boot = comparison.paired_bootstrap(
                per, "lightgbm", reference, segment, metric, n_boot, seed
            )
            rule = comparison.fold_rule(result.scores, "lightgbm", reference, segment, metric)
            rows.append(
                {
                    "segment": segment,
                    "reference": reference,
                    "metric": metric,
                    "lightgbm": boot.model_value,
                    "reference_value": boot.reference_value,
                    "diff": boot.diff,
                    "relative": boot.diff / boot.reference_value
                    if boot.reference_value
                    else np.nan,
                    "ci_low": boot.ci_low,
                    "ci_high": boot.ci_high,
                    "folds_better": rule.folds_better,
                    "n_folds": rule.n_folds,
                    "verdict": comparison.verdict(boot, rule),
                }
            )
    retention = pd.DataFrame(rows)

    gains = []
    fold_models: dict[str, dict[str, Any]] = {}
    for fold_name, model in lgbm.models.items():
        gain = pd.Series(model.point.feature_importance("gain"), index=model.point.feature_name())
        gains.append(gain / gain.sum())
        fold_models[fold_name] = {
            key: model.metadata[key] for key in ("best_rounds", "n_training_rows", "train_seconds")
        }
    importance = pd.concat(gains, axis=1).mean(axis=1).sort_values(ascending=False)
    fold_lines = [
        f"fold={i.fold} cutoff={i.cutoff_day} test_scored_share={i.test_scored_share:.4f}"
        for i in result.folds
    ]
    return LGBMStudy(
        summary,
        retention,
        tuning,
        chosen,
        strongest,
        reference_table,
        importance,
        fold_models,
        timings,
        _peak_rss_mib(),
        fold_lines,
    )


def _fmt(value: object, digits: int = 3) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(int(value))
    number = float(value)  # type: ignore[arg-type]
    return "n/a" if not np.isfinite(number) else f"{number:.{digits}f}"


def _table(frame: pd.DataFrame, digits: int = 3) -> str:
    headers = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(_fmt(v, digits) for v in row) + " |")
    return "\n".join(lines)


def _metric_table(
    summary: pd.DataFrame, models: Sequence[str], metrics: Sequence[str]
) -> pd.DataFrame:
    rows = summary[summary["group_type"].isin(["all", "segment"]) & summary["model"].isin(models)]
    order = {name: i for i, name in enumerate(("all", *SEGMENTS))}
    rows = rows[rows["group"].isin(order)].copy()
    rows["o1"] = rows["group"].map(order)
    rows["o2"] = rows["model"].map({m: i for i, m in enumerate(models)})
    rows = rows.sort_values(["o1", "o2"])
    out = rows[["group", "model"]].rename(columns={"group": "segment"}).reset_index(drop=True)
    for metric in metrics:
        out[metric] = [
            f"{_fmt(m)} ± {_fmt(s)}"
            for m, s in zip(rows[f"{metric}_mean"], rows[f"{metric}_std"], strict=True)
        ]
    return out


def render(study: LGBMStudy, provenance: Mapping[str, str]) -> str:
    """Markdown report. Every number comes from `study`."""
    retained = [
        str(segment)
        for segment, rows in study.retention.groupby("segment")
        if (rows["verdict"] == "better").all()
    ]
    decision = (
        f"**LightGBM earns retention** in: {', '.join(sorted(retained))}. "
        "In other segments the strongest reference remains the default."
        if retained
        else "**LightGBM is not retained**: in no segment does it beat the strongest reference "
        "on every primary metric."
    )
    models = ["seasonal_naive", "croston", "sba", "tsb", "kalman_selected", "lightgbm"]
    importance = study.importance.head(15).rename("gain share").reset_index()
    importance.columns = ["feature", "gain share"]
    fold_rows = pd.DataFrame(
        [
            {
                "fold": fold,
                "training rows": info["n_training_rows"],
                "train seconds (7 models)": info["train_seconds"],
                **{f"rounds {k}": v for k, v in info["best_rounds"].items()},
            }
            for fold, info in sorted(study.fold_models.items())
        ]
    )
    lines = [
        "# LightGBM forecaster: backtest results",
        "",
        "**Measured backtest results** on Inventra's 500-series M5 sample (CA_1, TX_1, WI_1), six",
        "rolling-origin test folds, 28-day horizon. Generated by `python -m",
        "inventra.models.lightgbm_study`; do not edit by hand. Not population-weighted; results",
        "describe this sample only. 'Better' means a consistent observed advantage (paired",
        "bootstrap over series + majority-of-folds rule), not a guarantee: the bootstrap treats",
        "series as independent, so its intervals are likely optimistic.",
        "",
        "## Decision",
        "",
        decision,
        "",
        "Rule (fixed before scoring test folds): LightGBM is retained in a segment only if it is",
        "'better' on every primary metric against that segment's strongest reference, chosen on",
        "the tuning folds. Primary metrics: MASE (smooth, erratic); MASE and pinball loss at 0.9",
        "and 0.95 (intermittent, lumpy); MASE and WAPE (all series).",
        "",
        "**Daily quantile bands are not inventory-ready.** They forecast single-day demand.",
        "Lead-time aggregation, calibration and inventory simulation are validated in the",
        "inventory step.",
        "",
        "## Provenance",
        "",
        _table(
            pd.DataFrame(
                {"item": list(provenance), "value": [f"`{v}`" for v in provenance.values()]}
            )
        ),
        "",
        "```text",
        *study.fold_lines,
        "```",
        "",
        "## Model and features",
        "",
        "- One global model; direct multi-horizon (h = 1..28 as a feature); Tweedie point",
        "  model (variance power 1.2) and one quantile model per p in {0.05, 0.25, 0.5, 0.75,",
        "  0.9, 0.95}, sorted to prevent crossing and clipped at 0.",
        "- 52 weekly training origins per fold; every target on or before the cutoff; masked",
        "  targets dropped. Features use raw recorded sales on or before each origin; masks are",
        "  never features. No item id (store, department, category only).",
        "- Early stopping validates on the final 28 training days (origin T-28) after training on",
        "  origins <= T-56, then refits on all origins with the chosen number of rounds.",
        "",
        "## Tuning (tuning folds 1689, 1717, 1745 only)",
        "",
        _table(
            study.tuning.pivot_table(
                index=["num_leaves", "min_data_in_leaf"], columns="segment", values="mase"
            ).reset_index()
        ),
        "",
        f"Chosen: num_leaves={study.chosen_config.num_leaves}, "
        f"min_data_in_leaf={study.chosen_config.min_data_in_leaf} (lowest overall tuning MASE).",
        "",
        "Strongest reference per segment (tuning MASE):",
        "",
        _table(study.reference_mase),
        "",
        "## Retention test (test folds)",
        "",
        _table(study.retention),
        "",
        "## Accuracy by segment (mean ± sd over 6 test folds, same quantile set for all)",
        "",
        _table(_metric_table(study.summary, models, ["wape", "mase", "bias"])),
        "",
        _table(
            _metric_table(
                study.summary,
                models,
                ["pinball_q0.9", "pinball_q0.95", "coverage_50", "coverage_90"],
            )
        ),
        "",
        "Nominal coverage is 0.50 and 0.90. Interval methods differ by model (residual",
        "quantiles for seasonal naive, negative binomial for the Croston family, empirical",
        "residuals for Kalman, quantile regression for LightGBM), so pinball differences mix",
        "the level forecast with the interval method.",
        "",
        "## Feature importance (point model, mean gain share over test folds)",
        "",
        _table(importance),
        "",
        "## Runtime and memory",
        "",
        _table(
            pd.DataFrame(
                {
                    "phase": [*study.timings, "peak resident memory (MiB)"],
                    "value": [
                        *(round(v, 1) for v in study.timings.values()),
                        round(study.peak_rss_mib),
                    ],
                }
            )
        ),
        "",
        _table(fold_rows),
        "",
        "## Limitations",
        "",
        "- One sample of 500 series from three stores; not population-weighted; the same six",
        "  test folds have been used across Steps 2-5.",
        "- Bootstrap intervals assume independent series (likely too narrow); 20 comparisons",
        "  without family-wise correction.",
        "- Future prices are held at the last observed price; no promotion data.",
        "- The stockout mask is an experimental heuristic; it only drops training targets and",
        "  test scores, never features.",
        "- No item-id feature (planned ablation); 52 training origins (104 not yet justified).",
        "- Quantile models are trained separately; crossing is removed by sorting.",
        "",
    ]
    return "\n".join(lines)


def save_final_model(
    panel: pd.DataFrame,
    config: PipelineConfig,
    lgbm_config: LGBMConfig,
    out_dir: Path,
    dataset_hash: str,
) -> Path:
    """Train on every available day with the chosen configuration and save it for the app.

    Training masks are computed from the full available history (the cutoff is the last day),
    exactly as for a fold whose cutoff is today.
    """
    from inventra.evaluation.masks import FoldMasks, history_frame, training_flags

    last = int(panel["d_num"].max())
    fold = Fold("final", "test", last)
    rows = panel.sort_values(["id", "d_num"], kind="stable").reset_index(drop=True)
    flags = training_flags(rows, fold, config)
    masks = FoldMasks(
        train_unavailable=flags["is_unavailable"].to_numpy(dtype=bool),
        train_probable_stockout=flags["is_probable_stockout"].to_numpy(dtype=bool),
        test_unavailable=np.zeros(0, dtype=bool),
    )
    model: TrainedModel = train(
        history_frame(rows, masks),
        None,
        lgbm_config,
        QUANTILES6,
        metadata={"dataset_hash": dataset_hash, "purpose": "app"},
    )
    target = out_dir / f"lightgbm_{dataset_hash[:12]}_cutoff{last}"
    model.save(target)
    return target


def main(argv: Sequence[str] | None = None) -> int:
    """Run the study, write the report and optionally save an app model artefact."""
    parser = argparse.ArgumentParser(description="Run the Step 5 LightGBM study.")
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("docs/results/lightgbm.md"))
    parser.add_argument("--artifacts", type=Path, help="also train and save an app model here")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        panel = pd.read_parquet(args.panel)
    except (FileNotFoundError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    manifest = args.panel.with_name(args.panel.name.replace(".parquet", ".manifest.json"))
    meta = json.loads(manifest.read_text()) if manifest.is_file() else {}
    config = PipelineConfig(**meta["config"]) if "config" in meta else PipelineConfig()
    dataset_hash = str(meta.get("dataset_hash", "unknown"))
    try:
        study = run_study(panel, config, args.bootstrap, args.seed)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    provenance = {
        "panel": args.panel.name,
        "dataset hash": dataset_hash,
        "bootstrap": f"{args.bootstrap} resamples, seed {args.seed}",
        "generated": datetime.now(UTC).date().isoformat(),
        "command": "python -m inventra.models.lightgbm_study " + " ".join(argv or sys.argv[1:]),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render(study, provenance) + "\n")
    print(f"report: {args.report}")
    print(study.retention.to_string(index=False))
    if args.artifacts:
        path = save_final_model(panel, config, study.chosen_config, args.artifacts, dataset_hash)
        print(f"model saved: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
