# Inventory optimisation: from forecasts to orders

This document sets out how Inventra will turn demand forecasts into replenishment decisions,
and how censored sales affect both the forecasts and the decisions. Formulas follow standard
inventory theory [silver2016inventory]. Citation keys refer to [references.bib](references.bib).
It contains no Inventra results.

## 1. Quantities and notation

| Symbol | Meaning |
| --- | --- |
| L | Supplier lead time in days, from placing an order to receiving it |
| R | Review period in days, the time between order decisions |
| D(a, b) | Total demand over days a..b (a random variable) |
| On hand | Physical stock available now |
| On order | Ordered but not yet received |
| Backorders | Unmet demand still owed (usually 0 in retail, where unmet sales are lost) |
| Inventory position (IP) | On hand + on order − backorders |
| α | Target cycle service level, the probability of no stockout in a cycle |
| q_α(X) | The α-quantile of X |

## 2. Policy comparison

| | Reorder point, continuous review (s, Q) | Order-up-to, periodic review (R, S) |
| --- | --- | --- |
| When to order | Whenever IP falls to or below the reorder point s | Every R days |
| How much | A fixed quantity Q (for example economic order quantity or a case-pack multiple) | S − IP, raised to the case pack |
| Reorder point or level | s = q_α(D over L) | S = q_α(D over L + R) |
| Demand window to protect | Lead time only | Lead time plus review period |
| Fits Inventra when | Stock is monitored continuously (live point-of-sale) | The retailer reviews on a schedule (for example weekly), which is typical for small shops |
| Strengths | Lower safety stock; reacts as soon as stock falls | Simple schedule; easy to batch supplier orders |
| Weaknesses | Needs continuous stock visibility | Must protect a longer window, so it holds more safety stock |
| Inventra default | A secondary scenario | The **primary policy** |

The plan's core formula is the order-up-to rule:

> Q = max(0, q_α(D over L + R) − available inventory)

Here "available inventory" is the inventory position: on hand plus on order. On-hand stock comes
from confirmed counts (manual entry, vision or invoices), never from model guesses.

## 3. Turning daily forecasts into a lead-time quantile

**Daily quantiles cannot be summed.** In general, the α-quantile of the sum of daily demands is
not the sum of the daily α-quantiles. Options, to be compared in the inventory step:

| Approach | How | Pros | Cons |
| --- | --- | --- | --- |
| Model cumulative demand directly | Train quantile models whose target is the demand total over L + R | Exactly the quantity needed | One model per (L + R) setting |
| Sample paths | Simulate daily trajectories and take quantiles of their sums | Handles any L + R | Needs a generative model (Kalman paths, DeepAR, bootstrap) |
| Parametric aggregation | Assume a count distribution (for example negative binomial) with the forecast mean and fitted dispersion, summed under an independence assumption | Cheap; respects counts | Independence and the distribution shape may be wrong for lumpy series |
| Empirical lead-time errors | From backtests, take quantiles of (actual − forecast) over L + R windows and add them to the forecast sum | Includes estimation error [prak2019general]; model-agnostic | Assumes the past error distribution persists |

Prak and Teunter [prak2019general] report that plugging parameter estimates into inventory
formulas leads to insufficient safety stock. This favours the sample-path and empirical-error
approaches over a plug-in Gaussian formula.

## 4. Safety stock and service measures

- **Safety stock** = q_α(D over L + R) − E[D over L + R]. This is what protects against demand
  uncertainty.
- **Cycle service level (α):** the probability of no stockout in a replenishment cycle. It sets
  the quantile directly.
- **Fill rate:** the share of demand met from stock. It is a different measure from α; the same
  α gives different fill rates for different demand shapes [silver2016inventory].
- **Service-level scenarios:** α ∈ {0.80, 0.90, 0.95, 0.98}. Each recommendation shows the α it
  used.

## 5. Forecast accuracy versus inventory performance

Forecast accuracy and inventory performance are evaluated separately. A more accurate point
forecast does not automatically give better inventory outcomes, because inventory performance
depends mostly on the upper tail. The metric comparison table is in
[evaluation_methodology.md](evaluation_methodology.md), section 6.

## 6. Stockout censoring

### 6.1 The problem

Recorded sales are the smaller of true demand and available stock. On stockout days, sales
understate demand. Fitting forecasts on these sales biases them downwards, and safety stock
derived from them is too low. That causes more stockouts, which censors more sales: a feedback
loop. Huh et al. [huh2011adaptive] address censored demand in a newsvendor setting using the
Kaplan–Meier estimator, which requires knowing which periods were censored.

### 6.2 What our data allows

M5 has no stock records, so censored days are unknown. Step 1 infers **probable stockouts**
heuristically: post-launch zero runs of at least 7 days that are implausible given the series'
selling rate over the prior 56 days. On the default panel this flags 8.17% of rows. There is no
ground truth, so this rate is a property of the heuristic, not a measured stockout rate.

### 6.3 Options

| Option | What it does | Pros | Cons | Plan |
| --- | --- | --- | --- | --- |
| (a) Mask | Exclude flagged days from training targets and evaluation; the Kalman filter treats them as missing | No invented demand; simple | Loses data; depends on flag quality | **Default** |
| (b) Impute | Replace flagged days with estimated demand | Keeps rows | Invents demand; circular (uses a forecast to make training data) | Not planned |
| (c) Censored likelihood | Treat flagged days as "demand ≥ sales" (Tobit-style) | Principled | Needs reliable censoring flags and custom models | Future work only |
| (d) Ignore | Use raw sales | A comparison point | Downward bias | Used only as a sensitivity comparison |

### 6.4 Planned checks

These will be run in later steps and reported as our own results.

1. **Flag sensitivity.** Vary stockout_min_run (5, 7, 10), the probability threshold (1e-2,
   1e-3, 1e-4) and the window length (28, 56, 84 days). Report flag rates by segment.
2. **Forecast effect.** For each model, report WAPE and bias with and without masking.
3. **Inventory effect.** Report how masking changes the order-up-to level S, and the simulated
   fill rate and stockout days.

### 6.5 Rules and limitations

- **Leakage rule:** the stockout flag uses whole zero runs, including future days. It is used
  only as a mask, never as a model feature.
- **The flag can be wrong:**
  - it can mistake a genuine demand collapse or a delisting for a stockout;
  - it misses short stockouts (under 7 days) and partial-day stockouts;
  - it ignores promotions and weekly seasonality;
  - it can flag a series that sells shortly after launch and then goes quiet.

## 7. Simulation design (Module C)

- **Replay:** run each backtest fold's 28-day horizon day by day. Each day, demand is the
  observed sales (unmasked days only). Each policy places orders, deliveries arrive after L
  days, and unmet demand is lost.
- **Comparison:** order-up-to driven by each forecaster's quantiles, against a simple retailer
  rule (for example "reorder when stock falls below last week's sales"), under the same L, R
  and starting stock.
- **Outputs:** fill rate, stockout days, average on-hand inventory and number of orders.
  Everything is labelled **simulated**.
- **Explicit assumptions:** starting stock, L, R and case pack are shown on every result. With
  observed sales as the demand source, the simulation inherits the censoring bias above, and
  this is stated alongside every result.
