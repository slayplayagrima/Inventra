# Database and batch serving pipeline (Step 7a)

The product serves **precomputed, immutable model runs** from a database. Models are fitted in
batch, and reads never trigger model fitting. Step 7b (the API) will read these tables; nothing
in 7a is exposed over HTTP yet.

## Data flow

```text
prepared panel (Step 1) ──load──► datasets / stores / products / series / daily_sales
Step 6 study ──export──► artifacts/inventory_calibration_<hash12>.json ──import──► calibration run
daily_sales ≤ cutoff ──Kalman LL+S7 (models.selection default)──► forecast run
                                                    (series_fits + 28-day forecasts)
daily_sales (last 28 days) ──deterministic rule──► inventory_snapshots (source="demo-simulated")
forecast run + calibration run + current stock ──order-up-to policy──► recommendation run
```

## Guarantees

- **Atomic runs.** Each run's `model_runs` row, already in its final "succeeded" state, and every
  row that references it are written in one transaction. Readers (`db/repository.py`) see only
  succeeded runs, so they never see a partial run. On any error everything rolls back, and a
  separate "failed" run is recorded with the error.
- **Immutable runs.** `model_runs`, `series_fits`, `forecasts`, `calibration_entries`,
  `recommendations` and `inventory_snapshots` refuse updates and deletes at the ORM level. New
  information means a new run or a new snapshot.
- **Every output references a run.** Forecasts, fits, calibration entries and recommendations
  carry `model_run_id`. Recommendation runs also reference their parent forecast and
  calibration runs, and each recommendation references its exact calibration entry and stock
  snapshot.
- **Provenance on every run:**
  - the dataset hash;
  - the code version (git commit, plus `-dirty` if the working tree had uncommitted changes, plus
    the package version);
  - the model, configuration, cutoff and timings.

## Calibration: supported versus validated

- **Supported:** a (model, segment, lead time, service level) is *supported* only if a
  calibration entry exists for it (currently L in {2, 7}, R = 7, alpha in {0.80, 0.90, 0.95,
  0.98}). Anything else is unsupported, and 7b will reject it rather than extrapolate.
- **Status:** each supported entry stores its own status from the Step 6 rule:
  - `validated`: within tolerance at the checked levels;
  - `not_validated`: checked, and outside tolerance;
  - `not_checked`: alpha outside the checked set {0.90, 0.95}.
- **The "all" entry:** the pooled fallback for segments missing from calibration, judged on
  overall coverage alone.
- **Warnings:** recommendations copy the status, plus a matching warning.

## Demo stock

M5 has no stock data. The batch pipeline therefore writes **deterministic demo stock**: 7 days
of each series' mean recorded daily sales over the last 28 days, rounded, with nothing on order.
It has `source = "demo-simulated"` and a note saying it is not a real count. Real or manual
counts, added later, are new snapshots and supersede it.

## Running it

```bash
uv run inventra-batch --database-url sqlite:///data/inventra.db all \
  --panel data/processed/m5_panel_<hash12>.parquet \
  --calibration artifacts/inventory_calibration_<hash12>.json
```

The calibration file comes from:

```bash
uv run python -m inventra.inventory.study --panel … --export-calibration …
```

Schema changes go through Alembic (`src/inventra/db/migrations`, revision 0001). Only portable
SQLAlchemy types are used, and SQLite foreign keys are enforced.

## Scope and limits

- **Data:** the M5 500-series sample (three stores; not population-weighted). Demo "today" is
  the last data day, 2016-05-22.
- **Models:** only Kalman LL+S7 is served. LightGBM, SBA and the other models remain offline
  experiments.
- **Forecast output:** point forecasts only. Daily bands are not stored or served, and safety
  stock comes only from the calibrated lead-time method.
- **Known limits:** recorded sales are stockout-censored demand, the stockout mask is a
  heuristic, and the research limits in [evaluation.md](evaluation.md) and
  [inventory.md](inventory.md) still apply.
