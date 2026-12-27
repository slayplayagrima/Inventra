# Data contract: sales and stock files

This page says what a sales or stock file must contain, how each value is read, and what an
absent row means. The rules are enforced by `src/inventra/ingest/`. A file that breaks them is
refused with a short reason and the first 50 data-row numbers involved (1 = the first row after
the header). Nothing is silently fixed or guessed.

Try a file first with `POST /api/v1/imports/sales/preview`. It reads the first 20 rows, suggests
a column mapping and reports errors, and it **stores nothing**.

## Files

- **CSV:**
  - **Encoding:** UTF-8 (with or without a byte-order mark), or Windows-1252 for files that are
    not valid UTF-8.
  - **Delimiter:** comma, semicolon, tab or `|`. The one used most in the header line wins.
  - **Numbers:** they must use a decimal point (`1.5`, not `1,5`).
- **Excel:**
  - **Version:** `.xlsx` only. Old `.xls` files are refused; save them as `.xlsx` or CSV.
  - **Sheet:** the first sheet is read, unless `sheet` names another.
  - **Header row:** the first row is the header, and its names must be distinct.
  - **Blank rows:** they are skipped.
  - **Date cells:** they are read as dates whatever their display format.
  - **Safety:** the archive's uncompressed size is capped at 256 MiB, which stops zip bombs. XML
    is parsed with `defusedxml`.
- **Size limits:** the same as in [api.md](api.md#limits-that-reject-or-exclude). That is, 50 MB
  per upload and 1,000,000 data rows.

## Column names

Each field is read from:

- the column you map it to, through `column_mapping` (a JSON object from field to column, such
  as `{"units": "Qty", "store_id": "Branch"}`);
- or else a column with the field's own name.

Nothing else is matched automatically. The preview suggests a mapping from common export header
names (for example `Qty`, `Item Code`, `Bill Date`, `Branch`, `UOM`, and the common invoice
export headers `StockCode`, `InvoiceDate` and `Invoice`/`InvoiceNo`), and you confirm it by
sending it back with the import.

## Sales: two formats

`format=daily` (the default) and `format=lines`.

### `daily`: one row per store, item and recorded date

| Field | Required | Notes |
| --- | --- | --- |
| `date` | yes | see [Dates](#dates) |
| `store_id` | yes | 1-20 characters, no `:` |
| `item_id` | yes | 1-60 characters, no `:` |
| `units` | yes | units **sold** that day, ≥ 0; whole for items sold by the piece |
| `returns_units` | no | units returned that day, ≥ 0; may be blank |
| `unit` | no | see [Units](#units); default piece |
| `sell_price` | no | ≥ 0; may be blank |
| `dept_id`, `cat_id` | no | one value per item |
| `state_id` | no | 1-10 characters |

A repeated (store, item, date) row is refused.

### `lines`: one row per bill line

| Field | Required | Notes |
| --- | --- | --- |
| `date` **or** `timestamp` | one of them | `date` is the store's day; a `timestamp` is assigned to the store's day as described in [Timezones](#timezones). If both columns exist and neither is mapped, `date` is used. |
| `store_id`, `item_id` | yes | as above |
| `units` | yes | the line quantity; a negative quantity is a return, or a stock adjustment when `return_bill_prefix` is given (see [Stock adjustments](#stock-adjustments)) |
| `is_return` | no | `yes`/`no`, `true`/`false`, `1`/`0`, `return`/`sale`, or empty |
| `unit` | no | see [Units](#units) |
| `sell_price` | no | the line's unit price |
| `bill_id` | no | counted in the report; needed for `return_bill_prefix` |
| `dept_id`, `cat_id`, `state_id` | no | as above |

Lines are summed per store, item and day:

- **Units:** the sum of sold quantities.
- **Returns:** the sum of returned quantities.
- **Price:** the units-weighted mean price of the sale lines. A day with only returns has no
  price.

Repeated identical lines are normal in bill exports and are kept.

## Returns: demand is gross units sold

A return is not negative demand, so returns **never reduce** `units`, the quantity that is
forecast. They are stored separately (`daily_sales.returns_units`) and reported:

- `returns.days_with_returns` and `returns.units_returned` in the gap report;
- the number of return lines in `lines.n_return_lines`.

A day on which an item was only returned still counts as an observed day with 0 units sold.

## Stock adjustments

Some exports also put stock corrections (damage, write-offs, recounts) on ordinary bills as
negative lines. They are not returns: no customer brought anything back. For bill lines with a
`bill_id`, the optional `return_bill_prefix` form field (for example `C` when cancellations are
bills `C536379`, …) separates them:

- a negative line is a **return** only if its bill starts with the prefix, or its `is_return`
  flag is set;
- any other negative line is a **stock adjustment**: it is neither demand nor a return, and it
  is dropped after counting (`lines.n_adjustment_lines` and `lines.adjustment_units` in the gap
  report). A day with only adjustments has no row for that item.

Without `return_bill_prefix`, every negative line is a return, as before. The preview suggests a
prefix (`suggested_return_bill_prefix`) when every bill made only of negative lines starts with
the same letters; it is applied only when you send it back.

## Units

The `unit` field can take these values:

| You write | Stored as |
| --- | --- |
| *(empty)*, `piece`, `pcs`, `pc`, `each`, `ea`, `nos`, `unit` | piece |
| `kg`, `kgs`, `kilogram` | kg |
| `g`, `gm`, `gram` | kg (divided by 1,000) |
| `l`, `ltr`, `litre`, `liter` | l |
| `ml`, `millilitre` | l (divided by 1,000) |

The rules:

- **One unit per item:** each item must have a single unit throughout the file. `g` and `kg`
  together are fine, because both become kg.
- **Whole pieces:** quantities of items sold by the piece must be whole numbers.
- **Weighed items:** kg and l items get forecasts, but **no order recommendation**. The
  lead-time uncertainty was calibrated on unit counts (the M5 benchmark), so a safety stock for
  kg would be an unsupported claim. A recommendation run lists them in its metrics under
  `unit_not_calibrated`, and the order list CSV lists them with `status` "unit not calibrated"
  and no quantity.

## Dates

- **Default format:** dates are read as `YYYY-MM-DD`.
- **Other formats:** pass `date_format`, one of `DD/MM/YYYY`, `MM/DD/YYYY`, `DD-MM-YYYY`,
  `DD.MM.YYYY` or `YYYY/MM/DD`. ISO dates are always accepted as well.
- **No guessing:** a date such as `03/04/2025` is 3 April or 4 March depending on the
  convention. A file with such dates and no `date_format` is refused, with a message saying so.
  The preview lists every supported format that reads all sampled dates
  (`date_format_candidates`).

## Timezones

A `timestamp` is read as ISO 8601 (`2024-03-01 18:40`, `2024-03-01T18:40:00+05:30`,
`2024-03-01T13:10:00Z`), or as `date_format` followed by `HH:MM[:SS]`. It becomes the store's
calendar day like this:

| Timestamp | `timezone` given (for example `Asia/Kolkata`) | No `timezone` |
| --- | --- | --- |
| no UTC offset | taken as store time; the day is its date | **refused**: the store's timezone is not assumed |
| with an offset such as `+05:30` | converted to `timezone` | the day in the offset it was written in |
| UTC (`Z` or `+00:00`) | converted to `timezone` | **refused**: a UTC export does not say where the store is |

For example, with `timezone=Asia/Kolkata`, `2024-03-01T18:29:59Z` falls on 1 March (23:59:59 in
India) and `2024-03-01T18:30:00Z` falls on 2 March. `timezone` must be an IANA name. The `date`
field never needs a timezone.

## What an absent row means

The `missing_day_policy` is required. It decides what an absent row inside an item's active
range means: `zero` (no sales) or `missing` (unknown). The full rules, the gap classes and the
limits are in [api.md](api.md#missing-days-the-policy-is-explicit).

What "no row" means depends on the format:

- **`daily`:** an export may or may not include zero-sales days. Choose the policy that matches
  your export.
- **`lines`:** a bill export never contains lines for items that did not sell. So an item with
  no line on a day when the store issued other bills most likely sold zero, and `zero` is
  usually right.
- **A day with no bills at all** in a store is a **store gap**, stored as missing (closed or not
  delivered), never as zero. More than `INVENTRA_CLOSURE_DAY_ALLOWANCE` (7) such days rejects
  the import.
- **Weekly closing days:** a shop that never trades on some weekdays declares them with the
  optional `closed_weekdays` field (`SAT`, `SAT,SUN`, or full names). A store-wide day without
  rows on a declared weekday is `closed`: stored as missing and masked like a store gap, but
  not counted towards the closure allowance or the missing share. A declared weekday on which
  the store did sell is an ordinary day. Closing days are never guessed: the preview suggests
  (`suggested_closed_weekdays`) weekdays without rows in at least 90% of their weeks in every
  store, and they apply only when you send them back.
- **Closing days in forecasts:** forecast runs predict 0 on the declared closing weekdays, so
  the planners order nothing for them.
- **Known limit (censoring):** a stockout day also has no lines, so it looks exactly like a
  zero-sales day. Recorded sales are censored demand.

## Dataset identity

The dataset id is a SHA-256 over:

- the normalised daily content: rows sorted, dates and numbers in canonical form, and returns
  and units added only when any are present;
- the column mapping;
- the policy and the thresholds;
- `closed_weekdays` and `return_bill_prefix`, only when given.

So:

- **Format:** a bill-line file and a daily file with the same daily content and mapping are the
  same dataset.
- **Line order:** reordering lines does not change the id.
- **Existing ids:** whole-unit files without returns get exactly the id they had before
  fractional units and returns were added, and files imported without `closed_weekdays` or
  `return_bill_prefix` keep the id they had before those fields existed.

## Stock files

CSV or `.xlsx`, read as above, with:

- `store_id`, `item_id` and `on_hand` (required);
- `on_order` (optional);
- `as_of_day` (optional, `YYYY-MM-DD`).

Every pair must be a series of the dataset. See [api.md](api.md#stock-import).

## Catalog and supply files

Six kinds of file describe what the shop sells and buys. They are read like sales files (CSV or
`.xlsx`, `column_mapping`, `sheet`, `date_format`), are not tied to a sales dataset, and are
sent to `POST /api/v1/catalog/{kind}`. Each file is all or nothing: one bad row refuses it,
with the row numbers. Recommendation runs with the supply planner use them (see
[inventory.md](inventory.md#supply-planner)); the default grid planner does not.

| Kind | Required | Optional |
| --- | --- | --- |
| `items` | `item_id`, `name` | `unit` (piece, kg or l; default piece), `dept_id`, `cat_id`, `status` (active or discontinued), `min_stock` and `max_stock` (both or neither; 0 ≤ min ≤ max, max > 0) |
| `item-aliases` | `alias_code`, `item_id` | `reason` (renamed, merged, supplier_code or other; default renamed), `note` |
| `suppliers` | `supplier_id`, `name` | `currency` (3 letters), `min_order_value` (needs a currency), `default_lead_time_days` (0-365), `order_weekdays` (such as `MON,THU`) |
| `supplier-items` | `item_id`, `supplier_id` | `supplier_sku`, `pack_size` (> 0, default 1), `moq` (≥ 0, default 0), `unit_cost` (≥ 0), `lead_time_days` (0-365), `preferred` (yes/no) |
| `open-orders` | `order_ref`, `supplier_id`, `store_id`, `item_id`, `qty_ordered` (> 0) | `qty_received` (≤ ordered, default 0), `order_day`, `expected_day` |
| `stock-counts` | `store_id`, `item_id`, `on_hand` (≥ 0) | `counted_on` (default: the upload's `as_of_day`, else today), `note` |

Rules:

- **Order of files:** items before anything that names an item; suppliers before supply terms
  and open orders. Stores come from a sales import. An unknown item, supplier or store refuses
  the file, so a typo cannot create a phantom record.
- **Units:** supply quantities (pack sizes, MOQs, orders, counts) are in the item's catalog unit
  and must be whole for items sold by the piece. Grams and millilitres are refused in the items
  file: write kg or l. An item's unit must match the unit it already has in imported sales.
- **Min/max stock:** the shop's own rule, in the item's unit, used only for mode M0 lines
  (too little history, kg or l items, or a supplier window beyond calibration): order up to
  `max_stock` once the stock position is at or below `min_stock`. An items file without these
  columns leaves the stored rule unchanged.
- **Master data** (items, aliases, suppliers, supply terms) is upserted by key: rows the file
  does not mention are left as they are. The report gives `n_inserted`, `n_updated` and
  `n_unchanged`.
- **Aliases** stand for a catalog item in one step: an alias never points at another alias, and
  an alias code is never also a live item code.
- **Preferred supplier:** at most one per item, counting terms already stored. To switch, send
  `preferred=yes` for the new supplier and `preferred=no` for the old one in the same file.
- **MOQ and pack size:** an MOQ that is not a multiple of the pack size is accepted and listed
  in the report.
- **Open orders** are a snapshot: each file is the full list of orders open on its `as_of_day`
  (a form field). The snapshot with the newest `as_of_day` is current; older ones are kept.
  `order_day` may not be after `as_of_day`, and `expected_day` may not be before `order_day`.
- **Stock counts** are appended and never changed. The latest `counted_on` per store and item is
  current; two counts on the same day in different files: the later upload wins.
- **Audit:** every accepted file is recorded (kind, file name, SHA-256, report), and every row
  points at the file that last wrote it.

### Applying aliases to sales

`apply_item_aliases=true` on a sales import rewrites old codes to their catalog item before
daily totals are built, so a renamed or merged SKU keeps one history. Only the aliases that
matched a row join the dataset id, so storing unrelated aliases never changes it, and without
the field the id is unchanged. In a daily file, an old and a new code on the same day are
refused as duplicates (send one row per item and day).

The existing stock import (`POST /api/v1/imports/stock`) is unchanged and is still what order
quantities use, until the planner moves to stock counts and open orders.

## Not supported yet

- incremental (append) imports;
- automatic SKU matching (aliases are declared, never guessed);
- currency conversion between suppliers;
- multi-sheet imports;
- `.xls`;
- decimal commas.
