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

## Kalman filter (Step 4)

`src/inventra/models/kalman.py` adds linear Gaussian state-space forecasters, run in batches
across all series with NumPy.

| Model name | Variant | States |
| --- | --- | --- |
| `kalman_ll` | Local level | level |
| `kalman_ll_s7` | Local level with a weekly dummy seasonal | level, 6 seasonal |
| `kalman_llt` | Local linear trend | level, slope |

- **Estimation:** each series' variance ratios (process ÷ observation noise) maximise the
  concentrated log-likelihood over a log-spaced grid. The observation variance has a closed
  form. Fitting uses the fold's training window only. The first 7 observed days of each series
  are left out of the likelihood, because the start is approximately diffuse.
- **Masked days:** they are treated as missing, so the filter skips the update. The study also
  runs a "fed as zeros" variant for comparison.
- **Forecasts and intervals:**
  - forecasts are h-step means clipped at 0;
  - Gaussian intervals (`--kalman-intervals gaussian`, names ending `_gauss` in the study) are
    mean ± z·sd, clipped at 0;
  - empirical intervals (the default) use quantiles of the standardised one-step residuals
    from the last 364 training days, scaled by each horizon's predicted standard deviation.
- **Cross-check:** one-step predictions match statsmodels `UnobservedComponents` for LL+S7 and
  LLT, on 2 series with missing days. statsmodels is a dev-only dependency, used only in this
  test.

### Study and retention (`kalman_study.py`)

```bash
uv run python -m inventra.models.kalman_study \
  --panel data/processed/m5_panel_<hash12>.parquet --report docs/results/kalman.md
```

The protocol is fixed before any test fold is scored.

1. **On the three tuning folds:**
   - tune Croston, SBA and TSB per segment;
   - choose each segment's Kalman variant by mean per-series MASE;
   - choose each segment's best Croston-family method by the same measure.
2. **On the six test folds,** run everything once:
   - seasonal naive and the tuned Croston family;
   - each Kalman variant with both interval types;
   - local level fed with zeros on masked days (Q5);
   - local level with fixed noise ratios (Q2);
   - `kalman_selected`, which uses each series' segment variant.
3. **Retention:** the family is kept only if `kalman_selected` is "better" on every primary
   metric of at least one segment, against both seasonal naive and that segment's best
   Croston-family method. The same bootstrap and fold rule as Step 3 apply.

The measured results and the decision are in [results/kalman.md](results/kalman.md).

## LightGBM forecaster (Step 5)

### Harness change: raw sales for features

Forecaster histories now carry two columns:

- `target`: sales with masked training days set to missing. Models use it to skip, or drop,
  masked targets.
- `observed_sales`: the raw recorded sales up to the cutoff.

Feature builders use only `observed_sales`, so each feature can be recomputed from what was
recorded at its origin, with no dependence on masks derived from later days. Flags are still
never passed to forecasters.

### Features (`src/inventra/features/builder.py`)

Each row is one series x origin o x horizon h (1..28), and the target is day o + h.

- **Demand on days 1..o only:**
  - the last 7 days;
  - the last 4 values on the target's weekday, all on or before o;
  - rolling means over 7, 28, 56, 112 and 364 days;
  - a 28-day standard deviation;
  - the share of selling days over 28 and 112 days;
  - days since the last sale;
  - ADI and CV².
- **Known in advance for the target day:** weekday, day of month, month, ISO week, event name
  and type, the SNAP flag for the series' state, and h.
- **Price:** the last observed price on or before o, its ratio to the 364-day mean, and a
  "changed in the last 28 days" flag.
- **Ids:** store, department and category. Item id is excluded, as a future ablation.

### Model (`src/inventra/models/lightgbm_model.py`)

- **Training origins:** 52 weekly origins, T - 28 - 7k, so every target is on or before the
  cutoff T. Masked targets are dropped.
- **Early stopping:** trains on origins up to T - 56 and validates on origin T - 28 (the final
  28 training days). It then refits on all origins with the best number of rounds.
- **Point model:** Tweedie, with variance power 1.2.
- **Quantiles:** one quantile model per p in {0.05, 0.25, 0.5, 0.75, 0.9, 0.95}, sorted so
  they never cross and clipped at 0. These **daily bands are not inventory-ready**.
- **Save/load:** `point.txt`, `q<p>.txt`, `schema.json` (feature order and category vocabularies)
  and `metadata.json`. Loading refuses a schema that differs from the current builder.

### Study (`src/inventra/models/lightgbm_study.py`)

```bash
uv run python -m inventra.models.lightgbm_study \
  --panel data/processed/m5_panel_<hash12>.parquet --report docs/results/lightgbm.md \
  --artifacts artifacts
```

- **Tuning folds only:**
  - 4 configurations (num_leaves {31, 63} x min_data_in_leaf {100, 500}); the lowest overall
    mean MASE wins;
  - per segment, the strongest reference (seasonal naive, the best Croston-family method or
    the selected Kalman variant) is chosen by tuning MASE.
- **Test folds:** every model is scored on the same six quantiles, origins and masks.
- **Retention:** LightGBM is retained in a segment only if it is "better" than that segment's
  strongest reference on every primary metric (paired bootstrap and the majority-of-folds rule).
- **App model:** `--artifacts` trains a model on all available days for the app, saved under
  the git-ignored `artifacts/` folder.

The measured results are in [results/lightgbm.md](results/lightgbm.md).

### Interpretation and limits of the Step 5 results

These points come from the Step 5 engineering review and qualify everything in
[results/lightgbm.md](results/lightgbm.md).

1. **Modest, concentrated advantage.** LightGBM's incremental advantage over the selected
   Kalman model is modest and concentrated in smooth series: MASE 0.757 vs 0.772, a consistent
   observed advantage in 5 of 6 test folds. Overall, erratic and lumpy results show no clear
   difference, and intermittent MASE is worse (0.932 vs 0.916). The results do not establish
   broad superiority over Kalman.
2. **Long rolling averages dominate.** About 90% (90.3%) of the point model's split gain comes
   from the five rolling-mean features: mean_364 0.274, mean_112 0.262, mean_56 0.215, mean_28
   0.105 and mean_7 0.047. Calendar, event and price features carry little weight. Gain share
   describes how the trees split, not how much each feature contributes to accuracy.
3. **Daily quantile bands are not inventory-ready**, especially for intermittent demand (50%
   band coverage 0.61 ± 0.10 across folds). They forecast single-day demand and must not be
   used as lead-time safety stock.
4. **Low tuning sensitivity is not optimality.** The four tested configurations scored within
   0.004 MASE of each other on the tuning folds. That shows low sensitivity within this small
   grid, not that the configuration is globally optimal.
5. **SciPy is a runtime dependency.** It comes in through lightgbm. Deployment compatibility
   (Python version, platform wheels, image size) must be checked before hosting.
6. **Scope of the evidence.** Measured performance applies to the current 500-series sample
   (three stores, equal allocation per stratum, not population-weighted) and its six
   rolling-origin test folds, which have been reused across Steps 2-5.

For the first hosted version, Kalman remains the universal default model. LightGBM for smooth
series stays an opt-in candidate, activated only through a single model-selection layer, never
hardcoded across the API.

## Inventory (Step 6)

Lead-time demand calibration, replenishment policies and the simulated replay are documented
in [inventory.md](inventory.md). Forecast accuracy (this document) and inventory outcomes are
evaluated separately.
