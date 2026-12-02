"""Model comparison against a reference: paired bootstrap plus the majority-of-folds rule.

For each model, demand segment and metric, two checks are made against the reference
(seasonal naive by default). Lower is better for every metric used.

1. **Paired bootstrap over series.** The unit is a series: all its (fold, series) results move
   together, which keeps the dependence between folds of the same series. Each resample draws
   series with replacement and computes, for both models on the same draw, the metric as a
   ratio of sums (WAPE = sum|e| / sum y; pinball = sum loss / scored days; MASE = mean of
   per-series MASE). The 95% interval of (model - reference) comes from the 2.5% and 97.5%
   percentiles.
2. **Majority-of-folds rule.** Using the per-fold segment scores, the model must be better in
   more than half of the folds, and its mean per-fold improvement must exceed the standard
   deviation of the per-fold differences.

The verdict is **better** only if both checks agree that the model is better (the bootstrap
interval lies entirely below 0 and the fold rule holds). It is **worse** if both agree that it
is worse. Otherwise it is **no clear difference**. Segments are each fold's own segments,
computed from its training window.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from inventra.evaluation.backtest import quantile_column

REFERENCE = "seasonal_naive"
SEGMENTS: tuple[str, ...] = ("smooth", "erratic", "intermittent", "lumpy")
PRIMARY_METRICS: Mapping[str, tuple[str, ...]] = {
    "all": ("mase", "wape"),
    "smooth": ("mase",),
    "erratic": ("mase",),
    "intermittent": ("mase", "pinball_q0.9", "pinball_q0.95"),
    "lumpy": ("mase", "pinball_q0.9", "pinball_q0.95"),
}
N_BOOT = 2000
SEED = 42


def series_level(predictions: pd.DataFrame, quantiles: Sequence[float]) -> pd.DataFrame:
    """Per (model, fold, series) sums needed for every metric, with the fold's segment."""
    scored = predictions["scored"].to_numpy(dtype=bool)
    y = predictions["actual"].to_numpy(dtype=np.float64)
    frame = predictions[["model", "fold", "id", "segment", "scale"]].copy()
    frame["abs_err"] = np.abs(y - predictions["point"].to_numpy(dtype=np.float64)) * scored
    frame["actual_scored"] = y * scored
    frame["n_scored"] = scored.astype(np.int64)
    for p in quantiles:
        if p in (0.9, 0.95):
            f = predictions[quantile_column(p)].to_numpy(dtype=np.float64)
            loss = np.where(y < f, 2 * (1 - p) * (f - y), 2 * p * (y - f)) * scored
            frame[f"loss_{quantile_column(p)}"] = loss
    sums = {
        name: "sum"
        for name in frame.columns
        if name.startswith(("abs_err", "actual", "n_", "loss"))
    }
    per = frame.groupby(["model", "fold", "id"], observed=True).agg(
        {**sums, "segment": "first", "scale": "first"}
    )
    defined = (per["n_scored"] > 0) & per["scale"].notna()
    per["mase"] = np.where(
        defined, per["abs_err"] / per["n_scored"].clip(lower=1) / per["scale"], np.nan
    )
    return per.reset_index()


def _num_den(per: pd.DataFrame, metric: str) -> tuple[pd.Series, pd.Series]:
    if metric == "mase":
        ok = per["mase"].notna()
        return per["mase"].where(ok, 0.0), ok.astype(np.float64)
    if metric == "wape":
        return per["abs_err"], per["actual_scored"]
    if metric.startswith("pinball_"):
        return per[f"loss_{metric.removeprefix('pinball_')}"], per["n_scored"].astype(np.float64)
    raise ValueError(f"unknown metric {metric!r}")


@dataclass(frozen=True)
class BootstrapResult:
    """Paired bootstrap of (model - reference) for one segment and metric."""

    model_value: float
    reference_value: float
    diff: float
    ci_low: float
    ci_high: float
    n_series: int


def paired_bootstrap(
    per: pd.DataFrame,
    model: str,
    reference: str,
    segment: str,
    metric: str,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> BootstrapResult:
    """Resample series (with all their folds) to get a 95% interval for model - reference."""
    rows = per if segment == "all" else per[per["segment"] == segment]
    pairs = []
    for name in (model, reference):
        part = rows[rows["model"] == name].set_index(["fold", "id"])
        num, den = _num_den(part, metric)
        pairs.append(pd.DataFrame({f"num_{name}": num, f"den_{name}": den}))
    joined = pairs[0].join(pairs[1], how="inner")
    if joined.empty:
        nan = float("nan")
        return BootstrapResult(nan, nan, nan, nan, nan, 0)
    by_series = joined.groupby(level="id").sum()
    num_m, den_m = by_series[f"num_{model}"].to_numpy(), by_series[f"den_{model}"].to_numpy()
    num_r, den_r = (
        by_series[f"num_{reference}"].to_numpy(),
        by_series[f"den_{reference}"].to_numpy(),
    )
    model_value = num_m.sum() / den_m.sum() if den_m.sum() > 0 else float("nan")
    reference_value = num_r.sum() / den_r.sum() if den_r.sum() > 0 else float("nan")
    rng = np.random.default_rng(seed)
    n = len(by_series)
    draws = rng.integers(0, n, size=(n_boot, n))
    weights = np.zeros((n_boot, n))
    np.add.at(weights, (np.repeat(np.arange(n_boot), n), draws.reshape(-1)), 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = (weights @ num_m) / (weights @ den_m) - (weights @ num_r) / (weights @ den_r)
    boot = boot[np.isfinite(boot)]
    low, high = np.percentile(boot, [2.5, 97.5]) if boot.size else (np.nan, np.nan)
    return BootstrapResult(
        float(model_value),
        float(reference_value),
        float(model_value - reference_value),
        float(low),
        float(high),
        n,
    )


@dataclass(frozen=True)
class FoldRule:
    """Majority-of-folds check of model against reference for one segment and metric."""

    folds_better: int
    folds_worse: int
    n_folds: int
    mean_improvement: float
    spread: float

    @property
    def better(self) -> bool:
        """More than half the folds better, and mean improvement above the fold spread."""
        return self.folds_better > self.n_folds / 2 and self.mean_improvement > self.spread

    @property
    def worse(self) -> bool:
        """More than half the folds worse, and mean deterioration above the fold spread."""
        return self.folds_worse > self.n_folds / 2 and -self.mean_improvement > self.spread


def fold_rule(
    scores: pd.DataFrame, model: str, reference: str, segment: str, metric: str
) -> FoldRule:
    """Compare per-fold segment scores; improvement = reference - model (positive is better)."""
    group_type = "all" if segment == "all" else "segment"
    rows = scores[(scores["group_type"] == group_type) & (scores["group"] == segment)]
    table = rows.pivot_table(index="fold", columns="model", values=metric, aggfunc="first")
    if model not in table or reference not in table:
        return FoldRule(0, 0, 0, float("nan"), float("nan"))
    diff = (table[reference] - table[model]).dropna()
    spread = float(diff.std(ddof=1)) if len(diff) > 1 else float("nan")
    return FoldRule(
        int((diff > 0).sum()), int((diff < 0).sum()), len(diff), float(diff.mean()), spread
    )


def verdict(boot: BootstrapResult, rule: FoldRule) -> str:
    """Combine both checks into 'better', 'worse' or 'no clear difference'."""
    if boot.ci_high < 0 and rule.better:
        return "better"
    if boot.ci_low > 0 and rule.worse:
        return "worse"
    return "no clear difference"


def compare(
    predictions: pd.DataFrame,
    scores: pd.DataFrame,
    models: Sequence[str],
    quantiles: Sequence[float],
    reference: str = REFERENCE,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> pd.DataFrame:
    """One row per (model, segment, primary metric) with both checks and the verdict."""
    per = series_level(predictions, quantiles)
    rows = []
    for model in models:
        if model == reference:
            continue
        for segment in ("all", *SEGMENTS):
            for metric in PRIMARY_METRICS[segment]:
                if (
                    metric.startswith("pinball_")
                    and f"loss_{metric.removeprefix('pinball_')}" not in per
                ):
                    continue
                boot = paired_bootstrap(per, model, reference, segment, metric, n_boot, seed)
                rule = fold_rule(scores, model, reference, segment, metric)
                rows.append(
                    {
                        "model": model,
                        "segment": segment,
                        "metric": metric,
                        "model_value": boot.model_value,
                        "reference_value": boot.reference_value,
                        "diff": boot.diff,
                        "ci_low": boot.ci_low,
                        "ci_high": boot.ci_high,
                        "n_series": boot.n_series,
                        "folds_better": rule.folds_better,
                        "n_folds": rule.n_folds,
                        "mean_improvement": rule.mean_improvement,
                        "fold_spread": rule.spread,
                        "verdict": verdict(boot, rule),
                    }
                )
    return pd.DataFrame(rows)


def _fmt(value: float, digits: int = 3) -> str:
    return "n/a" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def render_report(
    *,
    summary: pd.DataFrame,
    comparison: pd.DataFrame,
    tuned: Mapping[str, Mapping[str, tuple[float, float, float]]],
    fold_lines: Sequence[str],
    provenance: Mapping[str, str],
) -> str:
    """Markdown report of measured backtest results. Every number comes from the run."""
    out = [
        "# Baseline forecasters: backtest results",
        "",
        "**Measured backtest results** on Inventra's 500-series M5 sample (stores CA_1, TX_1 and",
        "WI_1). This file is generated by `python -m inventra.evaluation.backtest --report`; do",
        "not edit it by hand. The sample uses equal allocation per store x category x pattern",
        "stratum, so totals are **not population-weighted**. Results describe this sample only.",
        "",
        "## Provenance",
        "",
        _table(["Item", "Value"], [[key, f"`{value}`"] for key, value in provenance.items()]),
        "",
        "## Folds and masks",
        "",
        "Six test folds with a 28-day horizon. Training masks are recomputed per fold from data",
        "up to the cutoff; test days are scored only where the full-history flags mark them",
        "available.",
        "",
        "```text",
        *fold_lines,
        "```",
        "",
        "## Tuned parameters (tuning folds 1689, 1717, 1745 only)",
        "",
        "Chosen by mean per-series MASE on the tuning folds, per segment at each fold's own",
        "cutoff. `__all__` is the fallback for segments without their own value.",
        "",
    ]
    tuned_rows = [
        [method, segment, _fmt(a, 2), _fmt(b, 2) if method == "tsb" else "-", _fmt(m)]
        for method, by_segment in tuned.items()
        for segment, (a, b, m) in by_segment.items()
    ]
    out += [
        _table(["Method", "Segment", "alpha", "beta", "tuning MASE"], tuned_rows)
        if tuned_rows
        else "Not tuned (default alpha = 0.1, beta = 0.1).",
        "",
        "## Accuracy by segment (mean ± standard deviation over the 6 test folds)",
        "",
    ]
    order = {name: index for index, name in enumerate(("all", *SEGMENTS))}
    rows = summary[summary["group_type"].isin(["all", "segment"])].copy()
    rows = rows[rows["group"].isin(order)]
    rows["order"] = rows["group"].map(order)
    rows = rows.sort_values(["order", "model"])

    def pm(row: pd.Series, name: str) -> str:
        return f"{_fmt(row[f'{name}_mean'])} ± {_fmt(row[f'{name}_std'])}"

    acc_rows = [
        [
            str(r["group"]),
            str(r["model"]),
            _fmt(r["n_series_mean"], 0),
            pm(r, "wape"),
            pm(r, "mase"),
            pm(r, "bias"),
            pm(r, "pinball_q0.9") if "pinball_q0.9_mean" in r else "n/a",
            pm(r, "coverage_50") if "coverage_50_mean" in r else "n/a",
            pm(r, "coverage_90") if "coverage_90_mean" in r else "n/a",
        ]
        for _, r in rows.iterrows()
    ]
    out += [
        _table(
            [
                "Segment",
                "Model",
                "Series",
                "WAPE",
                "MASE",
                "Bias",
                "Pinball q0.9",
                "50% coverage",
                "90% coverage",
            ],
            acc_rows,
        ),
        "",
        "Intervals differ by method: naive and seasonal naive use empirical residual quantiles;",
        "Croston, SBA and TSB use negative-binomial quantiles around their point forecast.",
        "Nominal coverage is 0.50 and 0.90.",
        "",
        "## Comparison with seasonal naive",
        "",
        "Difference = model - seasonal naive (negative is better). The 95% interval comes from a",
        f"paired bootstrap over series ({provenance.get('bootstrap', '')}). 'Folds better'",
        "counts test folds where the model beat seasonal naive. The verdict is 'better' or",
        "'worse' only if the bootstrap interval excludes 0 AND the majority-of-folds rule holds",
        "(more than half the folds, with mean improvement above the fold-to-fold spread).",
        "",
    ]
    comp_rows = [
        [
            str(r["model"]),
            str(r["segment"]),
            str(r["metric"]),
            _fmt(r["model_value"]),
            _fmt(r["reference_value"]),
            _fmt(r["diff"]),
            f"[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}]",
            f"{int(r['folds_better'])}/{int(r['n_folds'])}",
            f"{_fmt(r['mean_improvement'])} vs {_fmt(r['fold_spread'])}",
            f"**{r['verdict']}**",
        ]
        for _, r in comparison.iterrows()
    ]
    out += [
        _table(
            [
                "Model",
                "Segment",
                "Metric",
                "Model",
                "Seasonal naive",
                "Diff",
                "95% CI",
                "Folds better",
                "Mean improvement vs spread",
                "Verdict",
            ],
            comp_rows,
        ),
        "",
        "## Limits of these results",
        "",
        "- A single 500-series sample from three stores; not population-weighted.",
        "- Masked days (pre-launch, unpriced, probable stockout) are excluded from scoring. The",
        "  stockout flag is a heuristic, so results inherit its errors.",
        "- Croston-family forecasts are flat over the horizon and ignore weekday patterns,",
        "  prices and events.",
        "- The negative-binomial intervals ignore parameter uncertainty and use a dispersion",
        "  estimated from each series' own recent history.",
        "- The tuning grid is coarse (alpha, beta in {0.05, 0.1, 0.2, 0.3}).",
        "",
    ]
    return "\n".join(out)
