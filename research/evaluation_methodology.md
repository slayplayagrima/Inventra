# Evaluation methodology

This is the planned design for scoring every Inventra forecaster and inventory policy in the
same leakage-safe way. It is the specification for Step 2 (the evaluation harness). Nothing here
is implemented yet, and it contains no results. Citation keys refer to
[references.bib](references.bib).

## 1. Data under evaluation

- **Panel:** the Step 1 panel, 500 series × 1,941 days (d_1 to d_1941, 2011-01-29 to
  2016-05-22), from CA_1, TX_1 and WI_1.
- **Sample weighting:** the sample uses equal allocation per store × category × pattern
  stratum. Aggregate scores are therefore **not population-weighted**. We report them per
  segment and state this caveat wherever totals appear.

## 2. Rolling-origin backtest

| Fold | Training data (inclusive) | Forecast origin | Test horizon |
| --- | --- | --- | --- |
| 1 | d_1 – d_1773 | after d_1773 | d_1774 – d_1801 |
| 2 | d_1 – d_1801 | after d_1801 | d_1802 – d_1829 |
| 3 | d_1 – d_1829 | after d_1829 | d_1830 – d_1857 |
| 4 | d_1 – d_1857 | after d_1857 | d_1858 – d_1885 |
| 5 | d_1 – d_1885 | after d_1885 | d_1886 – d_1913 |
| 6 | d_1 – d_1913 | after d_1913 | d_1914 – d_1941 |

- **Expanding window:** each fold trains on all history up to its cutoff and forecasts the next
  28 days (h = 1..28) from that one origin.
- **Tuning folds:** hyperparameters are tuned only on folds that end on or before d_1773, for
  example origins at d_1689, d_1717 and d_1745. Test folds 1–6 are never used for tuning.
  - Caveat: Step 1 sampling used profiles computed up to d_1773, so the series were chosen
    with knowledge of the tuning windows' sales. This affects only which series are in the
    sample, not model fitting, and is documented.
- **Seeds:** fixed, so the same code, data and config reproduce the same scores.

## 3. Leakage rules

1. Models and features may only use rows with d_num at or before the fold's cutoff, plus
   calendar, event and SNAP values for the horizon, which are known in advance.
2. Prices in the horizon may only be used if they would be known at the origin. Default: hold
   the last observed price, to avoid using future prices.
3. Lag features must use lags of at least h, or recursive forecasting. Rolling statistics must
   end at the cutoff.
4. `is_probable_stockout` and `is_unavailable` are **never features**. They look ahead over whole
   zero runs, so they are used only as masks (section 5).
5. Demand segments for a fold are computed from that fold's training window only (section 4).
6. Automated tests will assert, per fold, that no training row has d_num after the cutoff and
   that features for horizon day h use no target values after the cutoff.

## 4. Demand segments

### 4.1 Per-fold segments (used in backtests)

- **Computed on:** days 1 to the fold's cutoff only.
- **Statistics:** the same SBC statistics as Step 1 [syntetos2005categorization]:
  - first_sale_day, n_nonzero;
  - ADI = (cutoff − first_sale_day + 1) / n_nonzero;
  - CV² = squared coefficient of variation of the non-zero sale sizes;
  - segment = smooth, erratic, intermittent, lumpy, or insufficient (fewer than two sales).
- **Use:** results for fold k are grouped by fold k's segments, so each series' segment can
  differ between folds.

### 4.2 Descriptive full-history segments (dataset profiling only)

- Computed once on all days, d_1 to d_1941.
- Used for describing the dataset (data card, plots).
- **Must never be used as training-time information in any fold.**

### 4.3 Proposed output files (exact names confirmed in the Step 2 proposal)

Both files are written next to the panel in `data/processed/`. They are git-ignored, carry the
same dataset hash, and are listed in the manifest.

- `demand_segments_<hash12>.csv`: descriptive, full history. Columns: `id`, `adi`, `cv2`,
  `segment`.
- `demand_segments_by_fold_<hash12>.csv`: backtests. Columns: `id`, `fold`, `cutoff_day`,
  `adi`, `cv2`, `segment`.

## 5. Masking

- **Excluded from scoring:** any (series, day) with `is_unavailable` = True (pre-launch,
  unpriced or probable stockout), unless an analysis says otherwise.
- **Training:** masked rows are dropped from training targets for supervised models. Per-series
  models skip them (the Kalman filter treats them as missing).
- **Sensitivity:** every headline table is also produced with masking turned off, so its effect
  is visible (see inventory_optimization.md, section 6.4).

## 6. Metrics

### 6.1 Forecast accuracy (computed on unmasked days in the test horizon)

| Metric | Definition | Why | Caveat |
| --- | --- | --- | --- |
| WAPE | Σ\|y − ŷ\| / Σy | Scale-free; robust to zero days | Dominated by high-volume series; undefined if Σy = 0 |
| MASE | mean\|y − ŷ\| ÷ (1/(T − 7)) Σ\|y_t − y_{t−7}\| on that series' own training data [hyndman2006another; hyndman2021fpp3] | Comparable across series; above 1 means worse than in-sample seasonal naive | Undefined when the training seasonal-naive error is 0; such series are reported separately, never dropped silently |
| Bias | (Σŷ − Σy) / Σy | Shows systematic over- or under-forecasting, critical for stock | Can hide offsetting errors |
| Pinball (quantile) loss | Q_p = 2(1 − p)(f − y) if y < f, else 2p(y − f), averaged over the quantiles [hyndman2021fpp3] | Proper scoring for quantiles; averaging over many p approximates CRPS [gneiting2007strictly] | Scale-dependent; we also report it scaled like MASE |
| Interval coverage | Share of y inside the central 50% and 90% intervals | Calibration check [gneiting2007probabilistic] | Coverage alone ignores interval width; report width too |
| PIT-style check | Histogram of the predictive CDF evaluated at y (randomised for counts) | Shows systematic miscalibration | Needs a full distribution, or approximating many quantiles |

Quantiles evaluated: p ∈ {0.05, 0.25, 0.5, 0.75, 0.8, 0.9, 0.95, 0.98}. These cover the 50% and
90% intervals and the service-level scenarios.

### 6.2 Inventory performance (simulation, reported separately)

| Metric | Definition | Why |
| --- | --- | --- |
| Fill rate | Demand met from stock ÷ total demand | The customer-facing service measure |
| Stockout days | Days with on-hand stock of zero and positive demand | Operational risk |
| Average inventory | Mean on-hand units per day | Holding cost proxy |
| Orders placed | Number of orders | Ordering effort |
| Cycle service level achieved | Share of cycles with no stockout | Compared with the target α |

### 6.3 Forecast accuracy versus inventory performance

| | Forecast-accuracy metrics | Inventory-policy metrics |
| --- | --- | --- |
| Question answered | How close are the forecasts to observed sales? | How well do orders serve customers at what stock cost? |
| Depends on | The forecaster | The forecaster and the policy, L, R, α, case packs and starting stock |
| Most sensitive to | The centre (point metrics) or the whole distribution (pinball loss) | The upper tail of lead-time demand |
| Data source | Backtests on observed sales | Simulation on observed (censored) sales |
| Report as | A measured backtest result | **Simulated** results with all assumptions stated |
| Pitfall | A low WAPE can come with poor upper quantiles | A good fill rate can come from overstocking |

## 7. Reporting

- **Breakdowns:** every metric is reported overall (with the population-weighting caveat), per
  per-fold segment, per store and per category. Each figure is the mean across folds, with its
  spread across folds.
- **Separate lists:**
  - series with undefined MASE;
  - folds where all target days are masked.
- **Labels:** each table states whether its numbers are backtest results (measured) or
  simulation results (simulated), plus the dataset hash, the code version and the config.

## 8. Decision rules

- **When a model counts as better:** a model "beats" another in a segment only if it is better
  on the primary metric for that segment in a majority of the six folds, and its mean
  improvement is larger than the fold-to-fold spread.
  - Primary metrics: MASE for smooth and erratic series; MASE plus pinball loss at 0.9 and 0.95
    for intermittent and lumpy series.
- **Retention:** a method is kept only if it beats seasonal naive and the best of Croston, SBA
  and TSB in at least one segment, and its complexity is justified (see model_comparison.md for
  the Kalman retention rule).
- **No result is assumed in advance.** Negative results are reported.

## 9. Computer vision evaluation (Module D, our own measurements)

On a small labelled set of controlled shelf photos, we will report:

- visible-count mean absolute error;
- mask IoU against hand-drawn masks;
- detection precision and recall at an IoU threshold;
- the product-association accuracy;
- the human correction rate.

These are reported separately for clean, occluded and crowded shelves. No figures from the
SAM 3 paper are presented as Inventra results.
