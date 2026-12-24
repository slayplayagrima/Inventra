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
3. `POST /api/v1/imports/calibration`: a calibration export from the Step 6 study.
4. `POST /api/v1/jobs/forecast` with `{"dataset_id": …}`, then poll `GET /api/v1/jobs/{id}`.
5. Download the results:
   - `GET /api/v1/exports/{recommendation_run_id}/orders.csv?lead_time_days=7&service_level=0.95`
   - `GET /api/v1/exports/{recommendation_run_id}/forecasts.csv`

Provenance: `GET /api/v1/datasets[/{id}]` (with the gap report) and `GET /api/v1/runs[/{id}]`.

Catalog and supply data (not yet used by order quantities): see [Catalog](#catalog).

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
  `closed` (missing, masked, and outside the closure allowance and the missing share). Known
  limit: forecasts still predict sales on those weekdays until the planner step (R1b).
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
[data-contract.md](data-contract.md#catalog-and-supply-files). Order quantities do not use
them yet; the planner step (R1b) will.

| Endpoint | What it does |
| --- | --- |
| `POST /api/v1/catalog/{kind}` | validate and store one file; `kind` is `items`, `item-aliases`, `suppliers`, `supplier-items`, `open-orders` or `stock-counts`. Form fields: `file`, `column_mapping`, `sheet`, `date_format`, `as_of_day` (the open-orders snapshot day, or the count day for undated counts; default today, UTC). Returns 201 with the import id and report, or 422 with the reason and row numbers. |
| `POST /api/v1/catalog/{kind}/preview` | check the first 20 rows against what is stored, with a suggested mapping; saves nothing |
| `GET /api/v1/catalog/items` | items in id order (`limit`, `offset`) |
| `GET /api/v1/catalog/items/{item_id}` | the item with its aliases, supply terms (preferred first, with the effective lead time), the current open-order lines and the latest count per store |
| `GET /api/v1/catalog/suppliers` | suppliers in id order |
| `GET /api/v1/catalog/imports` | accepted catalog files, newest first, with their reports |

## Calibration status on imported data

Lead-time uncertainty was calibrated and validated on the M5 benchmark sample. For any other
dataset, every recommendation is labelled:

- `calibration_status`: `transferred`
- warning: "uncertainty calibrated on the M5 benchmark sample, not validated on this dataset"

The benchmark status (`validated` / `not_validated` / `not_checked`) is kept as
`calibration_status_on_benchmark`. Only the supported settings exist: L ∈ {2, 7}, R = 7 and
α ∈ {0.80, 0.90, 0.95, 0.98}. Other settings return 404 with the supported list.

M5 imported through the API is a new dataset id, so it is also labelled `transferred`, even
though it is the same sample. That is conservative, and linking an import to its benchmark
origin is a possible follow-up.

## Exports

Exports are anchored on one recommendation run:

- **Forecasts:** `forecasts.csv` uses that run's parent forecast run.
- **Provenance headers:** both files carry `X-Inventra-Recommendation-Run`,
  `-Forecast-Run`, `-Calibration-Run`, `-Dataset` and `-Code-Version`.
- **Skipped series:** the order list includes every series of the run. Series
  without an order quantity appear with `status` "insufficient observed history" or "no stock
  position" and empty numbers.
- **kg and l items:** they are listed with `status` "unit not calibrated" and no quantity. The
  run's metrics also list them under `unit_not_calibrated`.
- **Formula injection:** any text cell starting with `=`, `+`, `-`, `@`, tab or carriage return
  is prefixed with `'`, so spreadsheets do not execute it. Numbers are written as numbers.

## Security model (demo)

- **API key:** every `/api` route needs `X-API-Key`.
  - The key is compared with `secrets.compare_digest`.
  - With no key configured, the API refuses all requests (503).
- **Open routes:** `/health`, `/ready` and `/docs` are open and expose no data.
- **Upload size:** the body limit is enforced by FastAPI while the body streams in (413).
- **Errors:** errors return a short message. Unexpected errors return "internal error" with no
  stack trace (details go to the server log).
- **CORS:** off unless `INVENTRA_CORS_ORIGINS` lists origins.
- **Not covered:** per-user accounts, rate limiting and audit logs. This is a single-tenant demo,
  not a multi-customer service.

## Jobs: single process only

A forecast job runs in a background thread, and only one runs at a time:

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
