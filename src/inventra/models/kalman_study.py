"""The Step 4 Kalman filter study, written to docs/results/kalman.md.

Protocol (fixed before looking at test results):

1. On the three **tuning folds only**:
   - tune Croston, SBA and TSB per segment (as in Step 3);
   - run the three Kalman variants (LL, LL+S7, LLT; MLE ratios, empirical intervals);
   - for each segment, pick (a) the Kalman variant with the lowest mean per-series MASE, and
     (b) the best of Croston, SBA and TSB by the same measure.
2. On the six **test folds**, run once:
   - seasonal naive, the tuned Croston, SBA and TSB, and each Kalman variant with empirical
     and Gaussian intervals;
   - LL with masked days fed as zeros (Q5);
   - LL with fixed noise ratios (Q2);
   - "kalman_selected", which forecasts each series with its segment's chosen variant.
3. **Retention:** the Kalman family is retained only if kalman_selected is "better" on every
   primary metric of at least one segment against BOTH seasonal naive and that segment's best
   Croston-family method. "Better" means the paired bootstrap and majority-of-folds rule of
   `inventra.evaluation.comparison` both agree.
"""

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from inventra.config import PipelineConfig
from inventra.evaluation import comparison
from inventra.evaluation.backtest import (
    DEFAULT_QUANTILES,
    FoldContext,
    Forecaster,
    SeasonalNaiveForecaster,
    run_backtest,
    summarize,
    validate_forecast,
)
from inventra.evaluation.splits import Fold, make_folds
from inventra.models import intermittent
from inventra.models.intermittent import series_mase
from inventra.models.kalman import (
    VARIANT_BY_NAME,
    VARIANTS,
    KalmanForecaster,
    Variant,
    days_to_adjust,
    make_kalman,
    steady_state_gain,
)

SEGMENTS = comparison.SEGMENTS
FIXED_Q: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0)
REFERENCE = "seasonal_naive"


@dataclass
class SelectedKalman:
    """Forecasts each series with the Kalman variant chosen for its segment on tuning folds."""

    name: str
    members: Mapping[Variant, KalmanForecaster]
    choice: Mapping[str, Variant]
    fallback: Variant
    used: dict[str, int] = field(default_factory=dict)

    def forecast(
        self,
        history: pd.DataFrame,
        future: pd.DataFrame,
        quantiles: Sequence[float],
        context: FoldContext,
    ) -> pd.DataFrame:
        """Combine member forecasts, row by row, by each series' segment at the cutoff."""
        parts = []
        for variant, member in self.members.items():
            out = validate_forecast(
                member.forecast(history, future, quantiles, context), future, quantiles, variant
            )
            wanted = {
                series
                for series in out["id"].unique()
                if self.choice.get(context.segments.get(series, ""), self.fallback) == variant
            }
            self.used[variant] = self.used.get(variant, 0) + len(wanted)
            parts.append(out[out["id"].isin(wanted)])
        return pd.concat(parts, ignore_index=True)


@dataclass
class StudyResult:
    """Everything the report needs."""

    summary: pd.DataFrame
    scores: pd.DataFrame
    per_series: pd.DataFrame
    tuned_intermittent: dict[str, dict[str, intermittent.Params]]
    best_intermittent: dict[str, tuple[str, float]]
    kalman_tuning: pd.DataFrame
    chosen_variant: dict[str, Variant]
    retention: pd.DataFrame
    q5: pd.DataFrame
    aic: pd.DataFrame
    mle_ratios: pd.DataFrame
    examples: pd.DataFrame
    lower_below_zero: dict[str, float]
    fold_lines: list[str]


def _best_by_segment(table: pd.DataFrame, label: str) -> dict[str, tuple[str, float]]:
    best: dict[str, tuple[str, float]] = {}
    for segment, rows in table.groupby("segment"):
        row = rows.sort_values(["mase_mean", label]).iloc[0]
        best[str(segment)] = (str(row[label]), float(row["mase_mean"]))
    return best


def _tune_intermittent(
    panel: pd.DataFrame, config: PipelineConfig, tune_folds: Sequence[Fold]
) -> tuple[dict[str, dict[str, intermittent.Params]], dict[str, tuple[str, float]]]:
    params: dict[str, dict[str, intermittent.Params]] = {}
    rows = []
    for method in intermittent.METHODS:
        tuning = intermittent.tune(panel, config, method, tune_folds)
        params[method] = tuning.params
        for segment, chosen in tuning.params.items():
            match = tuning.grid[
                (tuning.grid["segment"] == segment)
                & (tuning.grid["alpha"] == chosen.alpha)
                & (tuning.grid["beta"] == chosen.beta)
            ]
            rows.append(
                {
                    "segment": segment,
                    "method": method,
                    "mase_mean": float(match["mase_mean"].iloc[0]),
                }
            )
    best = _best_by_segment(pd.DataFrame(rows), "method")
    if intermittent.ALL_SEGMENTS in best:
        best["all"] = best[intermittent.ALL_SEGMENTS]
    return params, best


def _tune_kalman(
    panel: pd.DataFrame, config: PipelineConfig, tune_folds: Sequence[Fold]
) -> tuple[pd.DataFrame, dict[str, Variant], Variant]:
    members = [make_kalman(variant, "empirical") for variant in VARIANTS]
    result = run_backtest(panel, members, config, folds=tune_folds, quantiles=())
    per = series_mase(result.predictions)
    per["variant"] = per["model"].str.removeprefix("kalman_")
    by_segment = (
        per.groupby(["segment", "variant"], observed=True)["mase"]
        .agg(mase_mean="mean", n="count")
        .reset_index()
    )
    overall = per.groupby("variant")["mase"].agg(mase_mean="mean", n="count").reset_index()
    overall.insert(0, "segment", "all")
    table = pd.concat([by_segment, overall], ignore_index=True)
    best = _best_by_segment(table, "variant")
    choice = {segment: VARIANT_BY_NAME[variant] for segment, (variant, _) in best.items()}
    return table, choice, choice.get("all", "ll")


def _retention(
    per: pd.DataFrame,
    scores: pd.DataFrame,
    best: Mapping[str, tuple[str, float]],
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    rows = []
    for segment in ("all", *SEGMENTS):
        refs = {"seasonal naive": REFERENCE}
        if segment in best:
            refs[f"best Croston family ({best[segment][0]})"] = best[segment][0]
        for label, reference in refs.items():
            for metric in comparison.PRIMARY_METRICS[segment]:
                boot = comparison.paired_bootstrap(
                    per, "kalman_selected", reference, segment, metric, n_boot, seed
                )
                rule = comparison.fold_rule(scores, "kalman_selected", reference, segment, metric)
                rows.append(
                    {
                        "segment": segment,
                        "reference": label,
                        "metric": metric,
                        "kalman": boot.model_value,
                        "ref_value": boot.reference_value,
                        "diff": boot.diff,
                        "ci_low": boot.ci_low,
                        "ci_high": boot.ci_high,
                        "folds_better": rule.folds_better,
                        "n_folds": rule.n_folds,
                        "verdict": comparison.verdict(boot, rule),
                    }
                )
    return pd.DataFrame(rows)


def _aic(
    members: Mapping[Variant, KalmanForecaster], segments_by_fold: Mapping[str, pd.Series]
) -> pd.DataFrame:
    rows = []
    for fold_name, segments in segments_by_fold.items():
        aics = {}
        for variant, member in members.items():
            fit = member.cache[(fold_name, variant, "skip", None)]
            aics[variant] = pd.Series(fit.aic, index=fit.ids)
        table = pd.DataFrame(aics)
        table = table[np.isfinite(table).all(axis=1)]
        winner = table.idxmin(axis=1)
        for series, best_variant in winner.items():
            segment = segments.get(series, "unknown")
            rows.append({"fold": fold_name, "segment": segment, "best_aic": best_variant})
    frame = pd.DataFrame(rows)
    counts = frame.groupby(["segment", "best_aic"]).size().unstack(fill_value=0)
    total = frame.groupby("best_aic").size()
    counts.loc["all"] = total
    return (counts.T / counts.sum(axis=1)).T.reindex(columns=list(VARIANTS), fill_value=0)


def run_study(
    panel: pd.DataFrame, config: PipelineConfig, n_boot: int = 2000, seed: int = 42
) -> StudyResult:
    """Run the full pre-declared study protocol."""
    all_folds = make_folds(int(panel["d_num"].max()))
    tune_folds = [fold for fold in all_folds if fold.kind == "tune"]
    test_folds = [fold for fold in all_folds if fold.kind == "test"]
    if not tune_folds:
        raise ValueError("the study needs tuning folds; the panel is too short")
    tuned, best = _tune_intermittent(panel, config, tune_folds)
    kalman_tuning, choice, fallback = _tune_kalman(panel, config, tune_folds)

    caches: dict[Variant, dict] = {variant: {} for variant in VARIANTS}  # type: ignore[type-arg]
    empirical = {v: make_kalman(v, "empirical", cache=caches[v]) for v in VARIANTS}
    gaussian = {v: make_kalman(v, "gaussian", cache=caches[v]) for v in VARIANTS}
    selected = SelectedKalman(
        "kalman_selected",
        {v: make_kalman(v, "empirical", cache=caches[v]) for v in VARIANTS},
        {k: v for k, v in choice.items() if k != "all"},
        fallback,
    )
    zero = make_kalman("ll", "empirical", missing="zero", cache=caches["ll"], name="kalman_ll_zero")
    fixed = [
        make_kalman("ll", "empirical", fixed=(q,), cache=caches["ll"], name=f"kalman_ll_q{q:g}")
        for q in FIXED_Q
    ]
    forecasters: list[Forecaster] = [
        SeasonalNaiveForecaster(),
        *(intermittent.make_forecaster(m, tuned[m]) for m in intermittent.METHODS),
        *empirical.values(),
        *gaussian.values(),
        selected,
        zero,
        *fixed,
    ]
    result = run_backtest(panel, forecasters, config, folds=test_folds)
    summary = summarize(result.scores)
    per = comparison.series_level(result.predictions, DEFAULT_QUANTILES)
    retention = _retention(per, result.scores, best, n_boot, seed)

    q5_rows = []
    for segment in ("all", *SEGMENTS):
        boot = comparison.paired_bootstrap(
            per, "kalman_ll", "kalman_ll_zero", segment, "mase", n_boot, seed
        )
        q5_rows.append(
            {
                "segment": segment,
                "missing_mase": boot.model_value,
                "zero_mase": boot.reference_value,
                "diff": boot.diff,
                "ci_low": boot.ci_low,
                "ci_high": boot.ci_high,
            }
        )
    q5 = pd.DataFrame(q5_rows)

    segments_by_fold: dict[str, pd.Series] = {
        str(fold): frame.groupby("id")["segment"].first()
        for fold, frame in result.predictions[result.predictions["model"] == REFERENCE].groupby(
            "fold"
        )
    }
    aic = _aic(empirical, segments_by_fold)

    ratio_rows = []
    for fold_name, segments in segments_by_fold.items():
        for variant in VARIANTS:
            fit = caches[variant][(fold_name, variant, "skip", None)]
            for series, ratios in zip(fit.ids, fit.ratios, strict=True):
                ratio_rows.append(
                    {
                        "variant": variant,
                        "segment": segments.get(series, "unknown"),
                        "q_level": float(ratios[0]),
                        "q_second": float(ratios[1]) if len(ratios) > 1 else np.nan,
                    }
                )
    ratios = pd.DataFrame(ratio_rows)
    mle_ratios = ratios.groupby(["variant", "segment"]).agg(
        q_level_median=("q_level", "median"),
        q_level_p25=("q_level", lambda s: s.quantile(0.25)),
        q_level_p75=("q_level", lambda s: s.quantile(0.75)),
        q_second_median=("q_second", "median"),
    )

    examples = _examples(panel, result.predictions, caches["ll"], test_folds[-1], best)
    lower: dict[str, float] = {
        str(variant): float(np.mean(list(member.lower_below_zero.values())))
        for variant, member in gaussian.items()
    }
    fold_lines = [
        f"fold={i.fold} cutoff={i.cutoff_day} train_stockout_recomputed="
        f"{i.train_stockout_rate_recomputed:.4f} test_scored_share={i.test_scored_share:.4f}"
        for i in result.folds
    ]
    return StudyResult(
        summary,
        result.scores,
        per,
        tuned,
        best,
        kalman_tuning,
        choice,
        retention,
        q5,
        aic,
        mle_ratios.reset_index(),
        examples,
        lower,
        fold_lines,
    )


def _examples(
    panel: pd.DataFrame,
    predictions: pd.DataFrame,
    ll_cache: Mapping[tuple[str, str, str, tuple[float, ...] | None], object],
    fold: Fold,
    best: Mapping[str, tuple[str, float]],
) -> pd.DataFrame:
    """One median-id example series per segment: observed, filtered and forecast levels."""
    rows = predictions[predictions["fold"] == fold.name]
    fit = ll_cache[(fold.name, "ll", "skip", None)]
    level = pd.Series(fit.level[:, -1], index=fit.ids)  # type: ignore[attr-defined]
    window = panel[(panel["d_num"] > fold.cutoff_day - 28) & (panel["d_num"] <= fold.cutoff_day)]
    recent = window.groupby(window["id"].astype(str))["sales"].mean()
    reference = rows[rows["model"] == REFERENCE]
    out = []
    for segment in SEGMENTS:
        ids = sorted(reference.loc[reference["segment"] == segment, "id"].unique())
        if not ids:
            continue
        series = ids[len(ids) // 2]
        ref_rows = reference[reference["id"] == series]
        scored = ref_rows["scored"].to_numpy(dtype=bool)
        actual = ref_rows["actual"].to_numpy(dtype=float)
        record: dict[str, object] = {
            "segment": segment,
            "series": series,
            "train_last28_mean": float(recent[series]),
            "filtered_level_at_cutoff": float(level[series]),
            "actual_test_mean": float(actual[scored].mean()) if scored.any() else float("nan"),
        }
        models = (REFERENCE, best.get(segment, ("tsb", 0.0))[0], "kalman_ll", "kalman_selected")
        for model in models:
            values = rows.loc[(rows["id"] == series) & (rows["model"] == model), "point"]
            record[f"{model} forecast"] = float(values.mean())
        out.append(record)
    return pd.DataFrame(out)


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
    rows = summary[(summary["group_type"].isin(["all", "segment"])) & summary["model"].isin(models)]
    order = {name: i for i, name in enumerate(("all", *SEGMENTS))}
    rows = rows[rows["group"].isin(order)].copy()
    rows["order"] = rows["group"].map(order)
    rows["model_order"] = rows["model"].map({m: i for i, m in enumerate(models)})
    rows = rows.sort_values(["order", "model_order"])
    out = rows[["group", "model"]].rename(columns={"group": "segment"}).reset_index(drop=True)
    for metric in metrics:
        out[metric] = [
            f"{_fmt(m)} ± {_fmt(s)}"
            for m, s in zip(rows[f"{metric}_mean"], rows[f"{metric}_std"], strict=True)
        ]
    return out


def render(result: StudyResult, provenance: Mapping[str, str]) -> str:
    """Markdown report. Every number comes from `result`."""
    retained_segments = [
        str(segment)
        for segment, rows in result.retention.groupby("segment")
        if (rows["verdict"] == "better").all()
    ]
    decision = (
        f"**RETAINED** - kalman_selected passes the rule in: {', '.join(retained_segments)}."
        if retained_segments
        else "**NOT RETAINED** - in no segment does kalman_selected beat both seasonal naive "
        "and the best Croston-family method on every primary metric."
    )
    q_rows = []
    for q in FIXED_Q:
        q_rows.append(
            {
                "q": f"{q:g}",
                "steady-state gain": steady_state_gain(q),
                "days to absorb 90% of a step": str(days_to_adjust(q)),
            }
        )
    gauss_models = ["kalman_ll_gauss", "kalman_ll_s7_gauss", "kalman_llt_gauss"]
    emp_models = ["kalman_ll", "kalman_ll_s7", "kalman_llt"]
    lines = [
        "# Kalman filter study: backtest results",
        "",
        "**Measured backtest results** on Inventra's 500-series M5 sample (CA_1, TX_1, WI_1), six",
        "rolling-origin test folds, 28-day horizon. Generated by `python -m",
        "inventra.models.kalman_study`; do not edit by hand. The sample is not",
        "population-weighted. Results describe this sample only. Kalman filtering was not",
        "assumed to win: it is evaluated as its own model family under a rule fixed in",
        "advance.",
        "",
        "## Decision",
        "",
        decision,
        "",
        "Rule (from research/model_comparison.md): keep the family only if, in at least one",
        "segment, the per-segment selected Kalman variant is 'better' on every primary metric",
        "against BOTH seasonal naive and that segment's best Croston-family method. Primary",
        "metrics are MASE for smooth and erratic series, and MASE plus pinball loss at 0.9 and",
        "0.95 for intermittent and lumpy series; overall uses MASE and WAPE. 'Better' needs the",
        "paired bootstrap interval below 0 AND the majority-of-folds rule.",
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
        *result.fold_lines,
        "```",
        "",
        "## Selections made on the tuning folds only",
        "",
        "Kalman variant per segment (mean per-series MASE on tuning folds 1689, 1717, 1745):",
        "",
        _table(
            result.kalman_tuning.pivot_table(
                index="segment", columns="variant", values="mase_mean"
            ).reset_index()
        ),
        "",
        "Chosen: " + ", ".join(f"{k} -> {v}" for k, v in sorted(result.chosen_variant.items())),
        "",
        "Best Croston-family method per segment (tuning MASE): "
        + ", ".join(
            f"{k} -> {m} ({_fmt(v)})"
            for k, (m, v) in sorted(result.best_intermittent.items())
            if k != intermittent.ALL_SEGMENTS
        ),
        "",
        "## Retention test",
        "",
        _table(result.retention),
        "",
        "## Q1. Local level, LL+S7 or local linear trend?",
        "",
        "Share of series (pooled over test folds) for which each variant has the lowest AIC",
        "(from the concentrated likelihood):",
        "",
        _table(result.aic.reset_index().rename(columns={"index": "segment"})),
        "",
        "Backtest accuracy (mean ± sd over 6 test folds, empirical intervals):",
        "",
        _table(_metric_table(result.summary, emp_models, ["wape", "mase", "bias"])),
        "",
        "## Q2. Process and observation noise: responsiveness vs smoothing",
        "",
        "For the local level model the ratio q = process / observation variance sets the",
        "steady-state gain (the weight on each new day) and how fast a permanent change is",
        "absorbed (closed form, not data):",
        "",
        _table(pd.DataFrame(q_rows)),
        "",
        "Fixed-q local level against per-series maximum likelihood (test folds):",
        "",
        _table(
            _metric_table(
                result.summary,
                [*(f"kalman_ll_q{q:g}" for q in FIXED_Q), "kalman_ll"],
                ["wape", "mase", "pinball_q0.9"],
            )
        ),
        "",
        "Distribution of the maximum-likelihood ratios across series and test folds:",
        "",
        _table(result.mle_ratios, digits=6),
        "",
        "## Q3. Filtered level against observed sales and the baselines",
        "",
        "One example series per segment (median id in sort order) at the last test fold:",
        "",
        _table(result.examples.drop(columns=["series"])),
        "",
        "Accuracy against the baselines (test folds):",
        "",
        _table(
            _metric_table(
                result.summary,
                [REFERENCE, "croston", "sba", "tsb", "kalman_selected"],
                ["wape", "mase", "bias", "pinball_q0.9"],
            )
        ),
        "",
        "## Q4. Are the uncertainty estimates usable for inventory?",
        "",
        "Nominal coverage is 0.50 and 0.90. Share of Gaussian 5% lower bounds below zero before",
        "clipping: "
        + ", ".join(f"{k} {_fmt(v)}" for k, v in result.lower_below_zero.items())
        + ".",
        "",
        _table(
            _metric_table(
                result.summary,
                [*emp_models, *gauss_models],
                ["coverage_50", "coverage_90", "width_90", "pinball_q0.95"],
            )
        ),
        "",
        "## Q5. Masked days as missing vs fed as zeros (local level)",
        "",
        "Difference = missing - zeros in pooled MASE (negative favours treating them as",
        "missing), with a paired bootstrap 95% interval:",
        "",
        _table(result.q5),
        "",
        _table(_metric_table(result.summary, ["kalman_ll", "kalman_ll_zero"], ["wape", "bias"])),
        "",
        "## Limitations",
        "",
        "- Gaussian state-space models on sparse non-negative counts: means and bounds are",
        "  clipped at 0; the clipping share is reported above.",
        "- No price, promotion or event terms.",
        "- Variance ratios come from a coarse grid; parameter uncertainty is not in the",
        "  intervals.",
        "- The diffuse start uses a large prior variance; the first observed days of each",
        "  series are excluded from the likelihood.",
        "- Masks inherit the stockout heuristic's errors. Totals are not population-weighted.",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the study on the prepared panel and write the report."""
    parser = argparse.ArgumentParser(description="Run the Step 4 Kalman filter study.")
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("docs/results/kalman.md"))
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
    try:
        result = run_study(panel, config, args.bootstrap, args.seed)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    provenance = {
        "panel": args.panel.name,
        "dataset hash": str(meta.get("dataset_hash", "unknown")),
        "bootstrap": f"{args.bootstrap} resamples, seed {args.seed}",
        "generated": datetime.now(UTC).date().isoformat(),
        "command": "python -m inventra.models.kalman_study " + " ".join(argv or sys.argv[1:]),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render(result, provenance) + "\n")
    print(f"report: {args.report}")
    print(result.retention.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
