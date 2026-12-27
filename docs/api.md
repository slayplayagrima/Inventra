# HTTP API (Step 7b-lite)

The API lets a client import sales history and stock counts, run a forecast job, and download an
order list and forecasts as CSV. Every number it returns comes from an immutable model run in
the database (see [serving.md](serving.md)). The interactive docs at `/docs` (Swagger) are the
user interface for now. A React UI is planned for Step 8.

## Running it locally

```bash
INVENTRA_API_KEY=<a long random string> uv run inventra-api
```

`inventra-api` applies database migrations and then serves on `$PORT` (default 8000).
`INVENTRA_DATABASE_URL` picks the database (default `sqlite:///data/inventra.db`). Open
<http://127.0.0.1:8000/docs>, click **Authorize** and enter the key.

With `INVENTRA_WEB_DIST=web/dist` (after `npm run build` in `web/`), the same server also serves
the retailer web app at `/`; see [ui.md](ui.md).

## Workflow

1. Optional: `POST /api/v1/imports/sales/preview` with the file. It returns a suggested column
   mapping, the date formats that fit, suggested weekly closing days and return-bill prefix
   (read from the whole file), 20 parsed rows and any errors, and saves nothing.
1. `POST /api/v1/imports/sales`: a sales file (CSV or `.xlsx`, daily rows or bill lines) plus
   the required `missing_day_policy`. Optional form fields:
   - `format` (`daily` or `lines`);
   - `column_mapping`;
   - `sheet`;
   - `date_format`;
   - `timezone`;
   - `closed_weekdays` (for example `SAT`);
   - `return_bill_prefix` (bill lines only, for example `C`);
   - `apply_item_aliases` (`true` to rewrite old item codes with the stored SKU aliases).
2. `POST /api/v1/imports/stock`: stock counts for that dataset.
3. `POST /api/v1/imports/calibration`: a calibration export, from the Step 6 study (format 1)
   or the window study (format 2, every window W = 7 … 35 days).
3. Optional: `POST /api/v1/jobs/validation` with `{"dataset_id": …}` checks the uncertainty on
   the dataset's own history (see [Modes](#modes-m0-m1-m2-and-the-stock-check)).
4. `POST /api/v1/jobs/forecast` with `{"dataset_id": …}`, then poll `GET /api/v1/jobs/{id}`.
   Optional fields:
   - `planner`: `grid` (default) gives one line per series for every calibrated lead time and
     service level, with `case_pack`. `supply` gives one line per series from its supplier's
     terms, stock counts and open orders (see [Supply planner](#supply-planner));
   - `service_level` (supply planner only, default 0.95): must be a level of the calibration
     run, otherwise the job fails and names the available levels;
   - `validation_run_id` and `monitoring_run_id` (supply planner only): default to the
     dataset's newest validation and monitoring runs;
   - `case_pack` (grid planner only), `seed_demo_stock`.
5. Download the results:
   - `GET /api/v1/exports/{recommendation_run_id}/orders.csv?lead_time_days=7&service_level=0.95`
     (supply runs: `service_level` only, since each line has its supplier's lead time)
   - `GET /api/v1/exports/{recommendation_run_id}/forecasts.csv`
   - `GET /api/v1/exports/{recommendation_run_id}/purchase-orders.csv` (supply runs only)
6. Later, after importing newer sales: `POST /api/v1/jobs/monitoring` with
   `{"dataset_id": …}` (optional `recommendation_run_ids`) scores the earlier supply lines.

Provenance: `GET /api/v1/datasets[/{id}]` (with the gap report) and `GET /api/v1/runs[/{id}]`.

Catalog and supply data: see [Catalog](#catalog). The supply planner uses it.

## Sales import format

The full contract is in [data-contract.md](data-contract.md). In short:

- **Files:** CSV (UTF-8 or Windows-1252; comma, semicolon, tab or `|`) or `.xlsx`. Old `.xls`
  files are refused.
- **Formats:**
  - `daily`: one row per store, item and recorded date (`date`, `store_id`, `item_id`,
    `units`);
  - `lines`: one row per bill line (`date` or `timestamp`, `store_id`, `item_id`, `units`),
    summed into daily totals.
- **Demand is gross units sold.** Returns (negative line quantities, an `is_return` flag, or a
  daily `returns_units` column) are stored separately and never subtracted. With
  `return_bill_prefix`, negative lines on other bills are stock adjustments: counted in the
  report, left out of both demand and returns.
- **Weekly closing days:** `closed_weekdays` marks store-wide empty days on those weekdays as
  `closed` (missing, masked, and outside the closure allowance and the missing share). Forecast
  runs predict 0 on those weekdays.
- **Units:** an optional `unit` per item (piece, kg, g, l, ml; g and ml are converted). Pieces
  must be whole numbers. kg and l items get forecasts but no order recommendation.
- **Dates:** `YYYY-MM-DD` unless `date_format` says otherwise. Ambiguous dates such as
  `03/04/2025` are refused rather than guessed.
- **Timestamps:** a timestamp without a UTC offset, or a UTC one, needs `timezone` (for example
  `Asia/Kolkata`).
- **Column names:** other names can be mapped with `column_mapping`, a JSON object from field to
  column, for example `{"units": "qty", "date": "sale_date"}`.

Duplicate daily rows, bad dates, negative or fractional pieces, unknown units and unknown mapping
fields are rejected. The response gives the first 50 data-row numbers involved (1 = the first row
after the header).

## Missing days: the policy is explicit

An absent row is **never silently treated as zero demand**. `missing_day_policy` is required and
has no default. Every absent day of every store × item pair in the file is classified:

| Class | Definition | `zero` policy | `missing` policy |
| --- | --- | --- | --- |
| `prelaunch` | before the pair's first row | missing, masked | missing, masked |
| `store_gap` | after the store's first row, no row for **any** item of that store | missing, masked | missing, masked |
| `closed` | a `store_gap` day on a declared `closed_weekdays` weekday; outside the closure allowance and the missing share | missing, masked | missing, masked |
| `item_gap` | between two rows of the pair, store open | stored as 0, status `zero_filled` | missing, masked |
| `trailing_gap` | after the pair's last row, store open | stored as 0, status `zero_filled` | missing, masked |

- **"Missing, masked":**
  - The day is stored with NULL units and its status.
  - It is excluded from model fitting, demand profiling and the stockout heuristic.
  - It is never zero-filled.
- **Choosing a policy:** use `zero` only when an absent row really means "no sales that day"
  (for example, an export that omits zero-sales days). Use `missing` when absent rows may be
  lost data.
- **Pairs with no rows:** a store × item pair that never appears is not created. The gap report
  counts such pairs as `no_history`, and they get no forecast or order.

### Limits that reject or exclude

| Setting (environment variable) | Default | Effect |
| --- | --- | --- |
| `INVENTRA_CLOSURE_DAY_ALLOWANCE` | 7 | more `store_gap` days than this in any store rejects the import; declared `closed` weekdays do not count |
| `INVENTRA_MAX_MISSING_SHARE` | 0.20 | overall missing share above this rejects the import; a single series above it is excluded and listed as "too sparse" |
| `INVENTRA_MIN_OBSERVED_DAYS` | 56 | series with fewer observed days after their first sale get no order quantity ("insufficient observed history") |
| `INVENTRA_MAX_PANEL_ROWS` | 3,000,000 | pairs × days of the densified panel; above it the import is rejected with the computed size |
| `INVENTRA_MAX_IMPORT_ROWS` | 1,000,000 | data rows per file |
| `INVENTRA_MAX_UPLOAD_MB` | 50 | request body size (plus 64 KiB multipart overhead) |

- **Missing share:** missing days over post-launch days, leaving out `closed` days. Under the
  `zero` policy only store gaps count.
- **Gap report:** each import stores one on the dataset, with:
  - day-status counts;
  - per-store gap days;
  - the "too sparse" list;
  - the `no_history` count;
  - whether prices were present;
  - the format and file details (type, encoding, delimiter or sheet, `date_format`,
    `timezone`);
  - items per unit;
  - returns;
  - for bill lines, line, return-line and bill counts and the day-assignment rule, plus the
    adjustment counts when `return_bill_prefix` is given;
  - the declared `closed_weekdays` and per-store closed-day counts, when given.
- **Models:** Kalman LL+S7 skips missing days in its likelihood. LightGBM is refused for any
  dataset with missing days, because its lag features assume a contiguous history.

### Dataset identity

The dataset id is a SHA-256 over:

- the normalised content (rows sorted, dates and numbers in canonical form);
- the column mapping;
- the missing-day policy;
- the closure allowance;
- the maximum missing share;
- `closed_weekdays` and `return_bill_prefix`, only when given (so earlier ids are unchanged).

Re-importing the same file under the same rules returns the same id (`"created": false`).
Changing any rule gives a new dataset. Series ids are scoped to the dataset:
`<id[:12]>:<store>:<item>`.

## Stock import

The stock CSV has these fields:

- `store_id`, `item_id` and `on_hand` (required);
- `on_order` (optional, default 0);
- `as_of_day` (optional; defaults to the form field, else the dataset's last day).

Every pair must be a series of the dataset; otherwise the file is rejected, so a typo cannot
silently leave an item without stock.

Stock precedence:

- **Source:** imported counts have source `import`. A real count (any source other than
  `demo-simulated`) always beats demo stock.
- **Ordering:** among counts of the same kind, the latest `as_of_day` wins, then the newest row.

Demo stock is written only when a job asks for it (`seed_demo_stock: true`), and never for a
series that already has a real count.

## Catalog

Items, SKU aliases, suppliers, supply terms (pack size, MOQ, cost, lead time), open orders and
dated stock counts. The file contents and rules are in
[data-contract.md](data-contract.md#catalog-and-supply-files). Jobs with `planner: "supply"`
use them (see [Supply planner](#supply-planner)); the default grid planner does not.

| Endpoint | What it does |
| --- | --- |
| `POST /api/v1/catalog/{kind}` | validate and store one file; `kind` is `items`, `item-aliases`, `suppliers`, `supplier-items`, `open-orders` or `stock-counts`. Form fields: `file`, `column_mapping`, `sheet`, `date_format`, `as_of_day` (the open-orders snapshot day, or the count day for undated counts; default today, UTC). Returns 201 with the import id and report, or 422 with the reason and row numbers. |
| `POST /api/v1/catalog/{kind}/preview` | check the first 20 rows against what is stored, with a suggested mapping; saves nothing |
| `GET /api/v1/catalog/items` | items in id order (`limit`, `offset`) |
| `GET /api/v1/catalog/items/{item_id}` | the item with its aliases, supply terms (preferred first, with the effective lead time), the current open-order lines and the latest count per store |
| `GET /api/v1/catalog/suppliers` | suppliers in id order |
| `GET /api/v1/catalog/imports` | accepted catalog files, newest first, with their reports |

## Supply planner

A job with `"planner": "supply"` plans each series from its catalog data. The rules are in
[inventory.md](inventory.md#supply-planner). In short:

- **Item:** the sales item code, mapped through the SKU aliases.
- **Supplier:** the preferred one, or the only one. Otherwise the series is listed with
  `status` "choose a preferred supplier" (several suppliers, none preferred) or "no supplier
  terms".
- **Lead time and review period:** the item's lead time for that supplier (else the supplier's
  default), and the longest gap between the supplier's order days (7 without order days).
- **Uncertainty:** taken from the calibration entry with the same window W = L + R (with a
  format-2 calibration, every W from 7 to 35 days has an anchor or interpolated entry). When W
  was not calibrated, the error of the next longer calibrated window is used **in units**, and
  the line says "uncertainty borrowed from W=…, not validated". A window longer than every
  calibrated one gets `status` "lead time beyond calibration", unless the item has
  `min_stock`/`max_stock` (mode M0).
- **Stock:** the newest real count (stock count or stock import), rolled forward by recorded
  sales when it is older than the last sales day. On order is the outstanding quantity on the
  current open-orders snapshot.
- **Quantity:** raw, then the MOQ, then whole packs.
- **Minimum order value:** checked per supplier and store, and reported without changing any
  quantity.

`orders.csv` from a supply run adds `supplier_id`, `supplier_sku`, `pack_size`, `moq`,
`unit_cost`, `currency`, `order_value`, `stock_counted_on`, `on_hand_counted`,
`sold_since_count`, `on_order_source`, `quantity_steps`, `uncertainty`, `mode` and
`stock_check` (empty for grid runs,
except `pack_size`, which is the job's case pack). `purchase-orders.csv` has one block per supplier
and store: a `line` row per item to order, then a `total` row with the order value, the
supplier's minimum and the shortfall. Quantities are never topped up to reach the minimum.

## Modes M0, M1, M2 and the stock check

Every supply line has a `mode` (rules in [serving.md](serving.md#modes-on-supply-planner-lines-migration-0007)):

- **M2, validated on this dataset:** the window's uncertainty cell passed this dataset's own
  validation run (or the benchmark's own calibration, for the benchmark itself) and no
  monitoring run demoted it;
- **M1, provisional:** transferred, borrowed or not validated uncertainty;
- **M0, rule-based:** too little history, a kg or l item, or a window beyond calibration, for
  items with `min_stock` and `max_stock` in the items file: order up to max once the position is
  at or below min. Without them, the series is listed with its reason and no quantity.

**Stock check:** a count that differs from the previous count minus the sales since plus the
quantity received since (open-order lines, dated by expected day, else order day) by more than
3 units and 20% gives `status` "count this item", `order_quantity` 0 and the reason in the
warnings; the breakdown keeps the quantity it would have ordered. Demo stock or a count more
than 14 days old only adds the warning "stock unverified" and keeps the quantity.

**Validation job** (`POST /api/v1/jobs/validation`): rolling weekly origins on the dataset's
own sales, gates of at least 8 origins per half, 200 windows per cell, coverage within ±0.05
and a window MAE below the naive and seasonal-naive references. The run
(`GET /api/v1/runs/{id}`, kind `validation`) lists every check and the gate it failed. On the
six-item retail extract (four months) nothing passes: 4 calibration and 5 validation origins,
138 validation windows.

**Monitoring job** (`POST /api/v1/jobs/monitoring`): scores supply lines whose protection
window is covered by the dataset's sales (covered when sales ≤ order-up-to level, plus the mean
error), and demotes an M2 cell with at least 30 scored lines and coverage more than 0.05 from
the service level. `GET /api/v1/runs?kind=monitoring` lists them.

## Calibration status on imported data

Lead-time uncertainty was calibrated and validated on the M5 benchmark sample. For any other
dataset, every recommendation is labelled:

- `calibration_status`: `transferred`
- warning: "uncertainty calibrated on the M5 benchmark sample, not validated on this dataset"

The benchmark status (`validated` / `not_validated` / `not_checked`) is kept as
`calibration_status_on_benchmark`, per segment and service level, on every line (supply lines
included, also when the uncertainty is borrowed). Grid runs only have the supported settings:
L ∈ {2, 7}, R = 7 and α ∈ {0.80, 0.90, 0.95, 0.98}. Other settings return 404 with the
supported list.

M5 imported through the API is a new dataset id, so it is also labelled `transferred`, even
though it is the same sample. That is conservative, and linking an import to its benchmark
origin is a possible follow-up.

## JSON views for the web app

- `GET /api/v1/runs/{run_id}/lines`: the order list of one setting as JSON (the rows of
  `orders.csv`, from the same function, with `warnings` as a list), plus the settings the run
  stores. `service_level` defaults to 0.95; `lead_time_days` (grid runs) to 7.
- `GET /api/v1/runs/{run_id}/series/{series_id}`: the series' stored lines with the full
  breakdown, the forecast path, and the recorded sales of the last `history_days` (default 56;
  missing days have `units` null and their `day_status`).

## Exports

Exports are anchored on one recommendation run:

- **Forecasts:** `forecasts.csv` uses that run's parent forecast run.
- **Provenance headers:** both files carry `X-Inventra-Recommendation-Run`,
  `-Forecast-Run`, `-Calibration-Run`, `-Dataset` and `-Code-Version`.
- **Skipped series:** the order list includes every series of the run. Series
  without an order quantity appear with `status` "insufficient observed history" or "no stock
  position" (supply runs also: "no supplier terms", "choose a preferred supplier", "no lead time
  for the supplier", "lead time beyond calibration") and empty numbers.
- **kg and l items:** they are listed with `status` "unit not calibrated" and no quantity. The
  run's metrics also list them under `unit_not_calibrated`.
- **Formula injection:** any text cell starting with `=`, `+`, `-`, `@`, tab or carriage return
  is prefixed with `'`, so spreadsheets do not execute it. Numbers are written as numbers.

## Security model (demo)

- **API key:** every `/api` route needs `X-API-Key`, or the web app's session cookie.
  - The key is compared with `secrets.compare_digest`.
  - With no key configured, the API refuses all requests (503).
- **Web sign-in:** `POST /api/v1/session` with `{"api_key": …}` sets `inventra_session`, a random
  token (not the key) in an HttpOnly, SameSite=Strict, Secure cookie for 12 hours
  (`INVENTRA_SESSION_HOURS`; `INVENTRA_COOKIE_SECURE=false` only for local http tests). It
  returns a CSRF token.
  - With the cookie, every POST or DELETE must send that token in `X-CSRF-Token` (403 otherwise).
    GETs, including the CSV downloads, need only the cookie.
  - `GET /api/v1/session` returns the token again; `DELETE /api/v1/session` (with the token)
    signs out.
  - Sessions are kept in memory: a restart signs everyone out.
  - 10 wrong keys within 15 minutes make sign-in answer 429 until the window has passed (per
    process; `X-API-Key` requests are not affected).
- **Headers:** every response except `/docs`, `/redoc` and `/openapi.json` carries a strict
  Content-Security-Policy (scripts, styles and connections from the same origin only, no inline
  scripts, `frame-ancestors` from `INVENTRA_FRAME_ANCESTORS`, default `'self'`), plus
  `X-Content-Type-Options: nosniff` and `Referrer-Policy: no-referrer`.
- **Open routes:** `/health`, `/ready` and `/docs` are open and expose no data.
- **Upload size:** the body limit is enforced by FastAPI while the body streams in (413).
- **Errors:** errors return a short message. Unexpected errors return "internal error" with no
  stack trace (details go to the server log).
- **CORS:** off unless `INVENTRA_CORS_ORIGINS` lists origins.
- **Not covered:** per-user accounts, rate limiting beyond the sign-in throttle, and audit logs. This is a single-tenant demo,
  not a multi-customer service.

## Jobs: single process only

A job (forecast, validation or monitoring) runs in a background thread, and only one runs at a
time:

- **Busy:** a second request while one runs gets 409.
- **Scope:** the lock and the job registry are in memory in **one process**. Running several
  uvicorn workers or replicas would allow concurrent jobs and split the registry, and would need
  a shared lock and queue (a database lock or Redis).
- **Restarts:** the registry is lost on restart, but the runs a job wrote are durable,
  immutable database rows.

## Measured on this Mac (M5 sample through the API)

`scripts/m5_to_import_csv.py` imported the prepared 500-series sample as a client would:

- **File:**
  - 790,491 rows, 43.7 MiB;
  - leading pre-launch zero rows left out; they become `prelaunch` days and are masked exactly
    as before.
- **Times:**
  - import: 7.9 s;
  - forecast + recommendation job: 53 s (forecast 47.5 s).
- **Memory and storage:**
  - peak server memory: 1.24 GiB;
  - SQLite file: 131 MiB.
- **Parity:** the 14,000 forecasts are identical (maximum absolute difference 0.0) to the
  Step 7a batch run on the same sample, and all 500 segments agree.
- **Recommendations:** all 4,000 are labelled `transferred`, as described above.
