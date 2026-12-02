# Backtest harness

The harness in `src/inventra/evaluation/` scores every forecaster the same leakage-safe way.
It implements the design in
[research/evaluation_methodology.md](../research/evaluation_methodology.md).

## Running it

```bash
uv run inventra-data prepare            # panel + demand-segment files
uv run python -m inventra.evaluation.backtest --folds test
```

`--panel PATH` selects a panel explicitly. `--folds tune|test|all` picks which folds to run.
The command runs the two reference baselines and prints mask statistics per fold, then a
summary per model and group. Its numbers are a **harness check, not a model comparison**.

## Folds (`splits.py`)

Folds are anchored at the end of the data, with a 28-day horizon:

| Kind | Cutoff days (train on 1..cutoff) | Test window |
| --- | --- | --- |
| tune | 1689, 1717, 1745 | the 28 days after each cutoff, all ending by day 1773 |
| test | 1773, 1801, 1829, 1857, 1885, 1913 | the 28 days after each cutoff, the last ending on day 1941 |

- **Tuning:** only tuning folds may be used for tuning. Their windows never overlap a test
  window.
- **Short datasets:** folds with fewer than 28 training days are dropped, which lets the tests
  run on small data.
- **Guard:** `split_fold` checks that training rows end at the cutoff.

## Leakage rules enforced in code

| Rule | Where | Test |
| --- | --- | --- |
| Training rows end at the cutoff | `split_fold`, `assert_no_leakage` | `test_split_fold_respects_cutoff_and_horizon`, `test_leakage_guard_raises` |
| Forecasts do not depend on any day after the cutoff | runner | `test_forecasts_do_not_depend_on_the_test_window` |
| Forecasters never see availability flags | `history_frame`, `future_frame`, `assert_no_flag_columns` | `test_forecasters_never_see_flags_future_sales_or_future_prices` |
| The future frame has no sales; prices are held at the last observed value | `future_frame` | same test |
| Segments use only data up to each fold's cutoff | `segments_at_cutoff` | `test_segments_ignore_days_after_the_cutoff`, `test_segment_groups_use_the_folds_own_cutoff` |
| Training masks use only data up to the cutoff | `masks.fold_masks` | `test_training_masks_do_not_depend_on_future_days` |

## Masks (`masks.py`)

- **Training days:** availability flags (pre-launch, unpriced, probable stockout) are recomputed
  from the training window alone. A zero run that crosses the cutoff is judged only on its
  visible part. For example, a run that has lasted 6 days at the cutoff is not flagged (the
  minimum is 7), even though the full history shows 30 days.
- **Test days:** the panel's full-history flags decide which actuals are scored. They are never
  given to a forecaster.
- **Forecaster input:**
  - forecasters receive `target`, which is sales with masked training days set to missing;
  - they never receive any flag column;
  - stockout flags are never features.

## Segments (`segments.py`, written by the pipeline)

- **Statistics:** ADI, CV² and the SBC segment (smooth, erratic, intermittent, lumpy,
  insufficient), as defined in [data-pipeline.md](data-pipeline.md).
- **`demand_segments_by_fold_<hash12>.csv`:** columns `id, fold, cutoff_day, adi, cv2,
  segment`. One row per series per fold, each computed from that fold's training window only.
  Results are grouped by these segments.
- **`demand_segments_<hash12>.csv`:** columns `id, adi, cv2, segment`, computed on the full
  history. It is for **dataset description only** and is never used inside a fold.
- **Manifest:** both files are listed with their size, SHA-256 and row count.

## Metrics (`metrics.py`)

All metrics are computed on unmasked test days only.

| Metric | Definition |
| --- | --- |
| WAPE | Σ\|y − f\| / Σy (NaN if Σy = 0) |
| Bias | (Σf − Σy) / Σy |
| MASE | per series: MAE ÷ the in-sample lag-7 seasonal-naive MAE on that fold's training target; the group value is the mean over series. Series with an undefined scale are counted in `n_mase_undefined`, not dropped silently |
| Pinball loss | 2(1 − p)(f − y) if y < f, else 2p(y − f), at p = 0.05, 0.25, 0.5, 0.75, 0.8, 0.9, 0.95, 0.98; reported as the mean over p and separately at 0.9 and 0.95 |
| Coverage and width | Share of actuals inside the central 50% (0.25 to 0.75) and 90% (0.05 to 0.95) intervals, and the mean interval width |

Scores are reported per fold and model, for all series and by segment, store and category.
`summarize` gives the mean and standard deviation across folds. Aggregate scores are not
population-weighted, because the sample uses equal allocation per stratum.

## Reference baselines (`backtest.py`)

- **Naive:** every future day equals the last observed (unmasked) training value.
- **Seasonal naive (7-day):** each future day equals the last observed value on the same
  weekday, stepping back up to 52 weeks past masked days. If none is found, it falls back to
  the last observed value, then to 0.
- **Intervals:** both baselines get empirical residual quantiles from the last 364 training
  days (lag 1 for naive, lag 7 for seasonal naive), applied equally to every horizon and
  clipped at 0. These are reference intervals, not a tuned probabilistic model, and are
  expected to be miscalibrated at longer horizons.

## Adding a forecaster

Implement `forecast(history, future, quantiles)`. It must return one row per `(id, d_num)` in
`future`, with a `point` column and one `q<p>` column per quantile. The output must be
non-negative, have no missing values, and have quantiles that do not cross. The runner checks
all of this.

## Baseline forecasters (Step 3)

`src/inventra/models/intermittent.py` adds Croston, SBA and TSB. Each smooths per-series states
and forecasts a flat daily rate. Masked training days are skipped, never treated as zero
demand.

- **Croston:** size ÷ interval, both updated only on days with a sale.
- **SBA:** Croston × (1 − α/2).
- **TSB:** probability of a sale × size. The probability is updated on every observed day, so
  the forecast decays during long gaps.
- **Intervals:** negative-binomial, with the mean equal to the point forecast and the dispersion
  k = m² / (v − m) fitted to the series' own observed post-launch days over the last 364 days.
  Series that are not over-dispersed use Poisson. Parameter uncertainty is ignored.
- **Tuning (`--tune`):** α and β are taken from {0.05, 0.1, 0.2, 0.3}. They are chosen **per
  demand segment** by mean per-series MASE on the **three tuning folds only**. Each series uses
  its segment at each fold's own cutoff. `__all__` is the fallback setting.
- **Fold context:** forecasters also receive a `FoldContext` with the fold and each series'
  segment at the cutoff. It never contains availability flags.

### Comparison with seasonal naive (`evaluation/comparison.py`)

For each model, segment and primary metric, two checks are run:

- **Paired bootstrap over series:** 2,000 resamples with seed 42. All of a series' folds move
  together, giving a 95% interval for (model − seasonal naive).
- **Majority-of-folds rule:** the model must be better in more than half the folds, with a mean
  improvement larger than the fold-to-fold spread.

The verdict is "better" or "worse" only when both checks agree. Otherwise it is "no clear
difference".

Primary metrics are MASE for smooth and erratic series, and MASE plus pinball loss at 0.9 and
0.95 for intermittent and lumpy series. Overall results use MASE and WAPE.

```bash
uv run python -m inventra.evaluation.backtest \
  --models naive,seasonal_naive,croston,sba,tsb --tune --report docs/results/baselines.md
```

The measured results are in [results/baselines.md](results/baselines.md).
