# Database and batch serving pipeline (Step 7a, extended in 7b-lite)

The product serves **precomputed, immutable model runs** from a database. Models are fitted in
batch, and reads never trigger model fitting. The HTTP API ([api.md](api.md)) reads these tables
and starts batch jobs in the background.

## Data flow

```text
prepared panel (Step 1) or client import (CSV/.xlsx) ──load──► datasets / stores / products / series / daily_sales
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
  - the code version: the git commit of the package's repository, plus `-dirty` if tracked or
    untracked files differ, plus the package version. In a container without git,
    `INVENTRA_BUILD_SHA` is used.
  - library versions (numpy, pandas, sqlalchemy, pydantic, pandera);
  - the model, configuration, cutoff and timings.
  - Calibration runs also record the SHA-256 of the imported file, which is validated with
    Pydantic before anything is written.
- **Immutability is enforced in the application** (ORM events), not by the database. A raw SQL
  `UPDATE` would bypass it.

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
- **Transferred:** when the calibration run belongs to a different dataset from the forecast
  (any client import), every recommendation is labelled `transferred`. Its warning reads
  "uncertainty calibrated on the M5 benchmark sample, not validated on this dataset". The
  original status is kept in the breakdown.
- **Service levels:** stored as integer basis points (`service_level_bp`, 0.95 → 9500), so keys
  compare exactly. Migration 0002 converted existing rows.

## Stock

- **Demo stock:** M5 has no stock data, so the batch pipeline writes **deterministic demo
  stock**:
  - 7 days of each series' mean recorded daily sales over the last 28 days (missing days
    excluded), rounded, with nothing on order;
  - `source = "demo-simulated"` and a note saying it is not a real count.
- **Precedence:** a real count (manual, imported or confirmed) always beats demo stock,
  whatever the order the rows were written in. Demo stock is never written for a series that
  has a real count.
- **Missing stock:** series without a stock position, or with fewer than `min_observed_days`
  (56) observed days after launch, get no recommendation. They are listed in the run's metrics,
  and in the order-list export with a reason.
- **Weighed items:** series whose unit is kg or l (`series.unit`) get forecasts but no
  recommendation, because the lead-time calibration is for unit counts. They are listed in the
  run's metrics under `unit_not_calibrated`, and in the order-list export with `status` "unit not
  calibrated" and no quantity.

## Missing days

Imported datasets can have missing days:

- **Storage:** `daily_sales.units` is NULL, and `day_status` says why (`prelaunch`,
  `store_gap`, `item_gap`, `trailing_gap`; `zero_filled` marks policy zeros).
- **Units and returns (migration 0003):**
  - `daily_sales.units` is a float holding gross units sold, in the series' unit
    (`series.unit`: piece, kg or l). On the M5 sample the migrated database was 0.4% larger
    than before (SQLite stores whole floats compactly).
  - Returns are kept in `daily_sales.returns_units` and never subtracted from demand.
  - `datasets.import_format` and `import_options` record how the file was read.
  - See [data-contract.md](data-contract.md).
- **Fitting:** missing days are masked (unavailable), excluded from demand profiling, and they
  break zero runs in the stockout heuristic.
- **Models:** LightGBM is refused for datasets with missing days.
- **Prices:** for datasets without any prices, the "unpriced" mask is not applied (it would mask
  every day), and the forecast run records that.

See [api.md](api.md#missing-days-the-policy-is-explicit).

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

Schema changes go through Alembic (`src/inventra/db/migrations`, revisions 0001 to 0003). Only
portable SQLAlchemy types are used. At runtime, SQLite foreign keys are enforced, with a 30 s
lock wait. Migrations run with a plain engine, because SQLite table rebuilds need foreign keys
off. Downgrading 0003 is refused while any stored units are fractional. `inventra-batch init-db` or `inventra-api` applies them.

## Scope and limits

- **Data:**
  - the M5 500-series sample (three stores; not population-weighted), or client imports;
  - demo "today" is the last data day: 2016-05-22 for M5.
- **Models:** only Kalman LL+S7 is served. LightGBM, SBA and the other models remain offline
  experiments.
- **Forecast output:** point forecasts only. Daily bands are not stored or served, and safety
  stock comes only from the calibrated lead-time method.
- **Known limits:** recorded sales are stockout-censored demand, the stockout mask is a
  heuristic, and the research limits in [evaluation.md](evaluation.md) and
  [inventory.md](inventory.md) still apply.
