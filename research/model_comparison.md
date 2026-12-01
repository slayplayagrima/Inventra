# Model comparison and selection

This document compares the candidate forecasting methods for Inventra, sets out the Kalman
filter study, and records the include and exclude decisions. Citation keys refer to
[references.bib](references.bib). The evidence level of each source is given in
[literature_review.md](literature_review.md).

**These are not results.** Every "expected" or "suitable" entry below is a hypothesis from the
literature and from the structure of each method. Model rankings for Inventra will only come
from the backtests described in [evaluation_methodology.md](evaluation_methodology.md).

## 1. Candidate methods

| Method | Key assumptions | Demand segments it is designed for | Uncertainty output | Interpretability | Cost on our 500 series, 8 GB | Main risks | Sources |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Naive | The next value equals the last | None in particular (sanity floor) | None, unless residuals are added | Trivial | Negligible | Very noisy on intermittent series | [hyndman2021fpp3] |
| Seasonal naive (7-day) | Each day repeats the same weekday last week | Smooth series with a weekly pattern | Empirical residual quantiles | Trivial | Negligible | Copies one-off spikes and stockout zeros | [hyndman2021fpp3] |
| Croston | Independent demand sizes and intervals; estimates only update on demand days | Intermittent, lumpy | A mean rate; a distribution must be added | High | Negligible | Upward bias; never decays for obsolete items | [croston1972forecasting] |
| SBA | As Croston, with a bias correction factor (1 − α/2) | Intermittent, lumpy | A mean rate | High | Negligible | The correction assumes Croston's structure | [syntetos2005accuracy] |
| TSB | Demand probability is updated every period; size is updated on demand days | Intermittent, lumpy, obsolescence | A mean rate (probability × size) | High | Negligible | Can under-react after long gaps followed by a restart | [teunter2011intermittent] |
| Kalman, local level | Linear, Gaussian random-walk level plus noise | Smooth, erratic | Gaussian predictive mean and variance | High (level and noise variances) | Low (per series, maximum likelihood) | Negative forecasts and symmetric intervals on counts | [harvey1990forecasting; durbin2012time] |
| Kalman, local linear trend | As above, plus a stochastic slope | Series with persistent trend | As above, with wider intervals | High | Low to moderate | Can extrapolate spurious trends over 28 days | [harvey1990forecasting; durbin2012time] |
| Kalman with a 7-day seasonal component | As above, plus weekly seasonal states | Smooth series with weekly seasonality | As above | High | Moderate (more states) | More parameters than short or sparse series can support | [durbin2012time] |
| LightGBM, global | A shared mapping from features to demand across series; needs leakage-safe features | All, if features capture intermittency | Direct quantiles via the quantile objective | Moderate (SHAP) | Moderate; about 1M rows fits in 8 GB | Leakage, quantile crossing, overfitting | [ke2017lightgbm; lightgbm2025docs; januschowski2022trees] |
| DeepAR, global | An autoregressive recurrent network with a count likelihood; many related series | All, given enough series | Sample paths from the predictive distribution | Low | High (deep learning stack, tuning) | Small sample, cost, tuning time | [salinas2020deepar] |

## 2. Point versus probabilistic forecasting

| Aspect | Point forecasting | Probabilistic forecasting |
| --- | --- | --- |
| Output | One number per day, such as the mean or median | Quantiles, intervals or a full distribution |
| What inventory needs | Average demand (cycle stock) | Upper quantiles of demand over lead time plus review period (safety stock) |
| Typical scoring | WAPE, MASE, bias | Pinball (quantile) loss, CRPS, interval coverage, Winkler score |
| Pitfall on intermittent counts | The forecast that minimises absolute error is the median, which can be 0 [kolassa2016evaluating] | Needs calibration checks; the spread can be wrong even when the centre is right |
| Theory | — | Proper scoring rules reward honest forecasts [gneiting2007strictly]; aim for sharpness subject to calibration [gneiting2007probabilistic] |
| Inventra use | Reporting and cycle stock | Safety stock, service levels and stockout risk |

## 3. Prediction intervals and calibration methods

| Method | How it works | Strengths | Weaknesses for our data | Candidate for |
| --- | --- | --- | --- | --- |
| Gaussian intervals from the model | Mean ± z·σ from the model's own variance | Simple; built into the Kalman filter | Symmetric and can go below zero; wrong for counts | Kalman (a baseline to beat) |
| Empirical residual quantiles | Quantiles of past backtest errors added to the point forecast | Model-agnostic; includes estimation error [prak2019general] | Assumes errors are stable over time and across segments | Croston family, seasonal naive |
| Parametric count distribution | Fit a Poisson or negative binomial around the forecast mean | Respects counts and non-negativity | Needs the dispersion to be estimated; the shape may be wrong for lumpy series | Croston family, TSB |
| Direct quantile regression | Train for each quantile with pinball loss | Flexible; per-horizon and per-feature | Quantiles can cross; separate models per quantile | LightGBM |
| Conformal calibration | Adjust interval width using held-out residuals | Finite-sample coverage under exchangeability [romano2019conformalized] | Time series are not exchangeable, so coverage is only approximate | LightGBM, any model |
| Sample paths | Simulate future trajectories | Gives lead-time-sum quantiles directly | Needs a generative model | DeepAR, Kalman (Gaussian paths) |

## 4. The Kalman filter study (a dedicated step)

The Kalman filter is treated as an independent model family with its own implementation step.
It is not merged into another model and not assumed to win.

### 4.1 Model variants

1. **Local level (LL).** One state, the level. There are two variances: process noise σ²_η and
   observation noise σ²_ε.
2. **Local level with a 7-day seasonal component (LL+S7).** Adds weekly seasonal states.
3. **Local linear trend (LLT).** Adds a stochastic slope. It is included only to test whether a
   trend is justified.

### 4.2 Questions and how we will answer them

- **Q1: local level or local linear trend?**
  - Fit both per series on each fold's training data and compare one-step prediction-error
    likelihood (AIC) and backtest metrics per segment.
  - Our hypothesis, not a finding: LLT rarely helps at 28-day horizons, and can over-extrapolate.
- **Q2: how do process and observation noise affect responsiveness and smoothing?**
  - A grid of fixed signal-to-noise ratios q = σ²_η / σ²_ε (for example 0.001 to 1, log
    spaced) is compared with the maximum-likelihood estimate.
  - We report the steady-state gain, forecast lag after level shifts, and WAPE, MASE and pinball
    loss by segment.
  - In the standard theory, a low q gives a slow, smooth level; a high q tracks recent days
    closely [harvey1990forecasting].
- **Q3: filtered estimates against observed sales and other baselines.**
  - We plot the filtered level against observed sales for example series from each segment.
  - Kalman is compared with seasonal naive, simple exponential smoothing (to which LL is
    related) and the Croston family on the same folds and masks.
- **Q4: are its uncertainty estimates usable for inventory?**
  - Coverage of 50% and 90% Gaussian intervals per segment.
  - The share of lower bounds below zero.
  - Pinball loss at the service-level quantiles (for example 0.9 and 0.95).
  - The same metrics after replacing Gaussian intervals with empirical residual quantiles.
- **Q5: stockout-masked days.**
  - Masked days are treated as missing (no update step) instead of as zero demand, and compared
    with feeding zeros. This tests whether masking reduces downward bias.

### 4.3 Known limitations

These come from the method's assumptions, not from our results.

- **Intermittent and lumpy demand:** the Gaussian likelihood does not suit many zeros. Forecasts
  hover above zero and intervals can be negative. Count state-space models
  [snyder2012intermittent] or the Croston family are more appropriate.
- **Promotions and prices:** a basic filter has no regressors, so price effects need an extended
  model with explanatory variables. We would only build that if the basic filter earns its
  place.
- **Seasonality:** weekly patterns need extra seasonal states. Without them, the level absorbs
  weekday swings.
- **Stockout-censored observations:** zeros during stockouts pull the level down, unless those
  days are treated as missing. Our stockout flags are heuristic, so this is only a partial fix.
- **Non-negativity:** forecasts must be clipped at zero, which distorts the distribution.

### 4.4 Retention rule

The Kalman filter stays in the final model set only if, in at least one segment, it beats both
seasonal naive and the best of Croston, SBA and TSB on the agreed metrics (WAPE or MASE, and
pinball loss at the service quantiles) across the backtest folds. Otherwise it is documented as
evaluated and not retained, with its results kept in the evaluation report.

## 5. Include and exclude decisions

| Method | Decision | Reason |
| --- | --- | --- |
| Naive, seasonal naive | Include (benchmarks) | Required floor; MASE is scaled by seasonal naive |
| Croston, SBA, TSB | Include | Designed for the intermittent and lumpy segments that make up 283 of our 500 series |
| Kalman (LL, LL+S7, LLT) | Include as a separate step | Interpretable, handles missing days, gives uncertainty; kept only under the retention rule |
| LightGBM, global | Include (main machine learning model) | Strongest family in M5 [januschowski2022trees]; global models fit our setting [monteromanso2021locality]; memory-feasible |
| Conformal calibration of LightGBM quantiles | Include, conditionally | Only if raw quantiles are miscalibrated on earlier folds |
| DeepAR | Exclude from the core plan (optional, deferred) | Deep learning stack and tuning cost; M5 favoured trees; 500 series is small; only run if the core plan is finished |
| Count state-space models | Exclude for now; note as future work | Principled for intermittent demand, but they add a third per-series family; revisit if the Croston family and Kalman are both weak |
| Per-series ARIMA, Prophet | Exclude | Overlap with seasonal naive and Kalman, and don't address intermittency |
| Reproducing M5's weighted error measure and hierarchy | Exclude | Not our decision problem; our sample is not population-weighted |
| Copying M5 winning ensembles | Exclude | Complexity tuned to one competition's metric; poor explanatory value |

## 6. Recommended ML architecture

```text
prepared panel (Step 1) + availability masks
        │
        ▼
fold splitter (origins 1773, 1801, ..., 1913; 28-day horizon)
        │  training data strictly up to each origin
        ▼
per-fold demand segments (ADI and CV² from the training window only)
        │
        ▼
leakage-safe features (lags ≥ horizon or recursive; rolling stats up to origin;
calendar, events, SNAP, price as known at origin)
        │
        ├── benchmarks: naive, seasonal naive
        ├── intermittent: Croston, SBA, TSB
        ├── state space: Kalman LL / LL+S7 / LLT (masked days treated as missing)
        └── global: LightGBM (Poisson or Tweedie point; quantile objective)
        │
        ▼
per-horizon quantiles ──► calibration on earlier folds (if needed)
        │
        ▼
lead-time + review-period demand distribution
        │
        ▼
order-up-to / reorder-point policy ──► simulation (labelled simulated)
        │
        ▼
explanations: SHAP (LightGBM), level and variance decomposition (Kalman),
order-quantity breakdown
```

**Design rule: the stockout flag is never used as a feature.** It looks ahead over whole zero
runs, so it is used only to mask training rows and evaluation targets.
