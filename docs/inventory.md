# Inventory optimisation (Step 6)

Inventra turns daily demand forecasts into traceable order recommendations. It validates the
demand uncertainty those recommendations rely on separately, and never reuses daily forecast
bands as safety stock. Measured and simulated results are in
[results/inventory.md](results/inventory.md). The background research is in
[research/inventory_optimization.md](../research/inventory_optimization.md).

## Model selection

`src/inventra/models/selection.py` is the single place that decides which forecaster serves
each demand segment. Kalman LL+S7 is the default for every segment. LightGBM for smooth series
is opt-in (`lightgbm_for_smooth=True`). Overrides per segment are allowed and validated. The
inventory study and, later, the API ask this layer. No selection logic lives elsewhere.

## Demand over the protection window

An order placed now must cover demand until the next order arrives: W = L + R days, where L is
the lead time and R the review period.

- **Expected demand:** F = the sum of the daily point forecasts over the W days. A 28-day
  forecast is extended past day 28 by repeating its last week. That is exact for SBA (flat) and
  Kalman LL+S7 (no trend, 7-day seasonal pattern).
- **Safety stock (primary method):** standardised window errors e = (A - F) / sqrt(F + 1) are
  pooled per (model, demand segment, W). They come from tuning-fold windows at review offsets
  0, 7, 14 and 21 days, and only windows ending on or before the first test cutoff are used.
  Then SS = q_alpha(e) x sqrt(F + 1).
- **Comparison (Kalman only):** the cumulative Gaussian window distribution, built from the
  full state covariance across days.
- **Contrast, never used:** adding daily alpha-quantiles. Its sum is not the alpha-quantile of
  the sum.

### Validation rule (fixed in advance)

On the test folds, coverage = P(recorded window demand <= F + SS). The primary method is
**validated** for a (model, W, segment, alpha) when |coverage - alpha| <= 0.03 over all series
and <= 0.05 within the segment, checked at alpha = 0.90 and 0.95. Otherwise every
recommendation in that cell carries the warning "uncertainty not validated".

## Policies (`src/inventra/inventory/policy.py`)

- **Order-up-to (R, S), the primary policy:**
  - S = F_W + SS;
  - inventory position IP = on hand + on order (lost sales, so no backorders);
  - Q = max(0, S - IP), rounded up to the case pack.
- **Reorder point (s, Q), for comparison:** checked daily. When IP <= s = F_L + SS_L, order the
  forecast demand for R days.
- **Recommendations:** each `Recommendation` carries the expected demand over L and over L + R,
  the safety stock and its method, the service level and validation status, on hand, on order,
  IP, L, R, case pack, raw and rounded Q, the model, warnings and the assumptions.

## Simulation (`src/inventra/inventory/simulation.py`)

All results are **SIMULATED**.

- **Mechanics:** a day-by-day replay, vectorised across series. Orders arrive after L days,
  demand is met from stock, and unmet demand is lost.
- **Study setup:** the contiguous 168-day replay of the six test windows (days 1774-1941).
  Stock carries across folds, and every policy starts with the same stock: 14 days of each
  series' mean daily sales over the 28 days before the replay.
- **Forecast freshness:** forecasts are made at each fold origin and not refreshed within it.
  The retailer rule S = b x (28-day mean daily sales at the same origin) x W, with b in
  {1.0, 1.25, 1.5, 2.0}, uses the same information.

## Comparison at matched inventory

Each policy family traces a curve of fill rate against average stock (alpha for model
policies, b for the retailer rule). A candidate's fill rate is interpolated at the reference's
stock levels and never extrapolated. The fill-rate gain is tested with a paired bootstrap over
series and the majority-of-folds rule, and "better" needs both. Every simulated table is also
recomputed without the series-fold blocks that contain a probable-stockout day (the censoring
sensitivity).

## Running it

```bash
uv run python -m inventra.inventory.study \
  --panel data/processed/m5_panel_<hash12>.parquet --report docs/results/inventory.md
```

## Supply planner

`src/inventra/inventory/planner.py` is used by recommendation runs with `planner="supply"`.

- **Lead time and review period:** the item's lead time for its supplier, else the supplier's
  default. R is the longest gap between the supplier's order weekdays (MON,THU gives 4; one day
  or none gives 7). W = L + R.
- **Expected demand:** the daily forecast summed over W days, with the shop's closing weekdays
  at 0. Past the 28-day forecast, the last forecast week repeats. That is exact for the served
  Kalman LL+S7 model, which has no trend and a 7-day season.
- **Safety stock:** from the calibration entries of the line's segment (else "all") at the job's
  service level:
  - W calibrated: SS = q_W x sqrt(F_W + 1), as in the grid planner.
  - W not calibrated: the error of the smallest calibrated W' > W is borrowed **in units**, so
    SS = q_W' x sqrt(F_W' + 1), the safety stock of the longer window. It is not scaled down
    to W, because that scaling was never measured. The line says "uncertainty borrowed from
    W=W', not validated", and `uncertainty_validated` is false.
  - W longer than every calibrated window: no forecast-based quantity ("lead time beyond
    calibration"); see the modes below.
  - With a format-2 calibration ([results/calibration-windows.md](results/calibration-windows.md))
    every W from 7 to 35 days has its own entry: an anchor (W = 7, 9, 14, 21, 28, 35, calibrated)
    or an interpolated one (q linear in W between the neighbouring anchors). An interpolated
    entry is validated only when both anchors and every held-out window (W = 10, 17, 24) passed
    the Step 6 rule on the M5 test folds.
- **Validation status:** each line keeps `calibration_status` (`transferred` for imported data)
  and `calibration_status_on_benchmark`, the status of the entry it used for that segment and
  service level. For example, a smooth series at 0.90 stays `not_validated` if that cell was not
  validated.
- **Position:** IP = on hand + on order. See [serving.md](serving.md#stock) for where each
  comes from and how a stale count is rolled forward.
- **Quantity:** raw = max(0, S - IP). A positive raw quantity is lifted to at least the MOQ,
  then rounded up to whole packs. The steps are kept in the line's breakdown and in the order
  list's `quantity_steps`.
- **Minimum order value:** per supplier and store, the total value is compared with the
  supplier's minimum. A shortfall is reported, and quantities are not topped up.
- **Mode:** M2 when the line's uncertainty cell was validated on this dataset's own history
  (`services.validation`) and not demoted by monitoring; M1 for any other calibrated
  uncertainty; M0, the item's own min/max rule, for too little history, kg or l items, or a
  window beyond calibration. See [serving.md](serving.md#modes-on-supply-planner-lines-migration-0007).
- **Stock check** (`planner.check_stock`): the quantity is withheld ("count this item") only
  when the count differs from the previous count minus sales plus receipts by more than 3
  units and 20%; demo stock or a count more than 14 days old only warns ("stock unverified").

## Assumptions and limits

- **Policy assumptions:** lost sales; fixed, known L; R = 7; unlimited capacity; case pack 1;
  no costs (trade-offs only). The supply planner takes L, R, pack sizes and MOQs from the
  catalog, and still assumes the recorded lead times are right and fixed.
- **Borrowed uncertainty:** a borrowed safety stock is the longer window's own. How it compares
  with a safety stock calibrated for the shorter window has not been measured. With a format-2
  calibration only W below 7 days is borrowed.
- **Interpolated uncertainty:** checked only at the held-out W = 10, 17 and 24 on the M5 sample;
  on a shop's data it is checked by that shop's validation run, which needs far more history
  than the test extract has.
- **Censored demand:** recorded sales stand in for demand, and true demand on stockout days is
  unknown.
- **Pooled calibration:** errors are pooled per segment, and the sqrt(F + 1) scaling is an
  assumption. The alpha = 0.98 tails rest on few windows.
- **Stale forecasts:** forecasts are not refreshed within each fold, which understates a live
  system.
- **Sample:** one 500-series sample with reused test folds. Bootstrap intervals assume
  independent series.
