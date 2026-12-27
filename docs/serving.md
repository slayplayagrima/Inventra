# Database and batch serving pipeline (Step 7a, extended in 7b-lite)

The product serves **precomputed, immutable model runs** from a database. Models are fitted in
batch, and reads never trigger model fitting. The HTTP API ([api.md](api.md)) reads these tables
and starts batch jobs in the background.

## Data flow

```text
prepared panel (Step 1) or client import (CSV/.xlsx) ──load──► datasets / stores / products / series /
                                                    daily_sales, series_prices, calendar_days (compact)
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
  `recommendations` and `inventory_snapshots` refuse updates and deletes at the ORM level, as do
  the catalog's `catalog_imports`, `open_order_lines` and `stock_counts`. New information means
  a new run, a new snapshot or a new count.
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
  calibration entry exists for it. A format-1 export (the Step 6 study) has L in {2, 7}, R = 7;
  a format-2 export (`inventory.windows`, see
  [results/calibration-windows.md](results/calibration-windows.md)) has every window
  W = 7 … 35 days with R = 7. Each entry stores its window (`window_days` = L + R) and its kind:
  `anchor` (calibrated) or `interpolated` (q linear in W between two anchors). Nothing is
  extrapolated beyond the last anchor. Both formats import; format-1 entries are anchors.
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
- **Validated on this dataset (mode M2):** a validation job (`POST /api/v1/jobs/validation`,
  `services.validation`) repeats the window procedure on the dataset's own history (rolling
  weekly origins, earlier half calibrates, later half is scored) with extra gates: at least 8
  origins in each half, at least 200 scored windows per (segment, W), coverage within ±0.05
  overall and in the segment, and a window MAE below both the naive and the seasonal-naive
  references. It is stored as a `validation` run with its own calibration entries; only its
  `validated` entries give M2. A run whose gates fail is stored too, with the failed gate per
  cell in `metrics.checks`.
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
- **Supply planner:** a job with `planner: "supply"` uses the newest real stock count, from a
  catalog stock count or a stock import, whichever is dated later. Demo stock is used only when
  nothing real exists. A count older than the dataset's last sales day is rolled forward by the
  recorded sales after the count day (floored at 0), and the line says so. On order comes from
  the current open-orders snapshot; without any snapshot, from the stock import's `on_order`.
  Each line stores the stock count or snapshot and the open-orders import it used.
- **Stock check (supply planner, `planner.check_stock`):**
  - **Quantity withheld** (`count_mismatch`): the latest count differs from the previous count
    minus the sales recorded between them plus the quantity received between them by more than
    3 units and more than 20%. The line has `order_quantity` 0, the warning "count this item: …"
    and the status "count this item" in the order list; the quantity it would have ordered stays
    in the breakdown (`quantity_if_stock_is_right`).
  - **Warning only** (`stale_count`, `no_real_count`): a count more than 14 days older than the
    last sales day, or demo stock, adds "stock unverified: …" and keeps the quantity.
  - **Received** comes from the current open-orders snapshot (`qty_received`). The snapshot
    does not record when goods arrived, so a line's receipt is dated by its expected day, else
    its order day; lines with neither are left out. Deliveries missing from the snapshot make a
    later count look too high and withhold the quantity.
- **Weighed items:** series whose unit is kg or l (`series.unit`) get forecasts but no
  recommendation, because the lead-time calibration is for unit counts. They are listed in the
  run's metrics under `unit_not_calibrated`, and in the order-list export with `status` "unit not
  calibrated" and no quantity.

## Missing days

Imported datasets can have missing days:

- **Storage:** a missing day has NULL units, and `day_status` says why (`prelaunch`,
  `store_gap`, `item_gap`, `trailing_gap`; `zero_filled` marks policy zeros). Store gaps and
  item gaps always have a stored row; pre-launch days are implied (see below).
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

## Closing weekdays in forecasts

Forecast runs now write 0 for days that fall on the dataset's declared closing
weekdays (`closed_weekdays` at import). The run's `config.closed_weekdays` names them, and
`metrics.closed_forecast_days` counts the zeroed days. Datasets without closing weekdays get
exactly the same forecasts as before. Stored runs are not rewritten.

## Supply-planner lines (migration 0006)

Migration 0006 adds nullable columns to `recommendations`:

- `supplier_id`, `moq`, `unit_cost` and `order_value`;
- `stock_count_id` and `open_orders_import_id`;
- `planner` (`grid` for every existing line).

It also lets `inventory_snapshot_id` be empty, since a supply line may use a stock count instead.
Existing lines keep every value. Downgrading is refused while any supply-planner line exists.

## Modes on supply-planner lines (migration 0007)

Every supply-planner line has a `mode`:

| mode | when | quantity from |
| --- | --- | --- |
| M2, validated on this dataset | the uncertainty cell for exactly this window is `validated` on this dataset's own history (its validation run, or the benchmark's own calibration on the benchmark itself), and no monitoring run has demoted it | F_W + q·sqrt(F_W + 1) |
| M1, provisional | any other calibrated uncertainty: transferred, borrowed from a longer window, or not validated | F_W + q·sqrt(F_W + 1), with the matching warning |
| M0, rule-based | fewer than 56 observed days, a unit sold by weight or volume, or a window beyond every calibrated one | the item's own `min_stock`/`max_stock`: up to max once the position is at or below min |

An item in the M0 situations without `min_stock`/`max_stock` gets no line and is listed with
its reason, as before. M0 lines have no calibration entry (`calibration_entry_id` is NULL) and
`calibration_status` "rule_based". The supply job uses the dataset's newest validation and
monitoring runs unless others are named.

**Monitoring** (`POST /api/v1/jobs/monitoring`, `services.monitoring`) scores stored supply
lines once a newer sales import covers their whole protection window: covered when recorded
sales over the window are at or below the order-up-to level, and the error A − F_W. Lines are
matched by (store, item). Per (segment, uncertainty window, service level, mode) it reports the
scored count, coverage and mean error; an M2 cell with at least 30 scored lines and coverage
more than 0.05 from the service level is demoted, and the next supply run puts its lines in M1
with a warning. Monitoring never promotes a cell.

Migration 0007 adds `window_days` (filled as L + R), `kind` ("anchor" for existing rows) and
`n_origins` to `calibration_entries`; `mode` and `stock_check` to `recommendations`, whose
`calibration_entry_id` may now be NULL; and `min_stock`/`max_stock` to `catalog_items`. Existing
rows keep every value. Downgrading is refused while any interpolated entry, mode, M0 line,
validation or monitoring run, or min/max rule exists. On a copy of the local database (taken to
0006 first) upgrading took 0.38 s and downgrading 0.04 s, and every table was identical
afterwards.

The grid planner is unchanged. With a format-2 calibration it uses the anchor entries with a
lead time of at least one day (L = 2, 7, 14, 21, 28).

## Compact sales storage (migration 0004)

Most days of most items have no sales, so daily sales are not stored one row per day.
`inventra.db.sparse` encodes a dense panel when it is loaded, and decodes it again in
`panel_from_db`. Always read sales through `panel_from_db`, never from `daily_sales` alone.

- **Implied rows (not stored):**
  - days before a series' first day (`series.first_day`) are pre-launch: NULL units, status
    `prelaunch`;
  - from that day on, a day without a row is a zero with the dataset's implied zero status
    (`datasets.implicit_zero_status`). This is the most common zero status in the dataset:
    `observed` for daily files that list zero days, `zero_filled` for bill lines.
- **Stored rows (`daily_sales`):** every other day: units above zero, a missing day, returns,
  or a zero with a different status. So provenance is kept: a dataset with both observed and
  zero-filled zeros stores the less common kind explicitly.
- **Prices (`series_prices`):** one row per price change. A run lasts until the next change, and
  an unknown price is a run with NULL price.
- **Calendar (`calendar_days`):** SNAP flag and event per store and day.
- **Day numbers:** `d_num` counts from `datasets.first_d_num` on the dataset's first day.
- **Loading refuses** a panel where a series misses a day, `d_num` skips, or SNAP and events
  differ between items of one store on one day.

Measured:

| | Before | After |
|---|---|---|
| M5 sample rows (500 series x 1,941 days) | 970,500 daily rows | 470,251 sales + 1,900 price + 5,823 calendar rows |
| Fresh database with the M5 sample only (after VACUUM) | 119.3 MB | 53.6 MB |
| Loading the M5 sample | 7.4 s | 3.9 to 4.2 s (two runs) |
| `panel_from_db` on the M5 sample | 4.7 s | 1.9 to 2.0 s (two runs) |
| Migrating a copy of `data/inventra.db` (with its forecast and recommendation runs) | 127.3 MB | 65.6 MB, upgrade 7.3 to 7.4 s |

The "before" figures are one run each, all on one Mac. Very small datasets do not shrink: a test database with eight small imports grew from 0.7 to 0.8 MB, because the two new tables add a fixed overhead. Checks on every fixture, the tiny M5 dataset and the full
M5 sample confirm that `panel_from_db` returns exactly the same frame as before. On the migrated
copy, all 14,000 M5 forecasts were identical to the stored run (largest difference 0.0).

The 3,000,000-row import limit (`max_panel_rows`) is unchanged. It bounds memory during
forecasting, which still works on the dense panel.

## Running it

```bash
uv run inventra-batch --database-url sqlite:///data/inventra.db all \
  --panel data/processed/m5_panel_<hash12>.parquet \
  --calibration artifacts/inventory_calibration_<hash12>.json
```

The calibration file comes from the Step 6 study (format 1, W = 9 and 14) or the window study
(format 2, W = 7 … 35):

```bash
uv run python -m inventra.inventory.study --panel … --export-calibration …
uv run python -m inventra.inventory.windows --panel … --export-calibration …
```

Schema changes go through Alembic (`src/inventra/db/migrations`, revisions 0001 to 0007). Only
portable SQLAlchemy types are used. At runtime, SQLite foreign keys are enforced, with a 30 s
lock wait. Migrations run with a plain engine, because SQLite table rebuilds need foreign keys
off. Downgrading 0004 writes every dense row back, so nothing is lost; on the M5 copy it took 8.0 s. Downgrading 0003 is refused while any stored units are fractional. 0005 only adds the catalog and supply tables; on a copy of the local database (at 0004) upgrading took 0.27 s and downgrading 0.01 s, and every existing table was identical afterwards. Downgrading 0005 drops the catalog and supply data. `inventra-batch init-db` or `inventra-api` applies them.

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
