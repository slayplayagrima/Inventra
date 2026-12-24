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
names (for example `Qty`, `Item Code`, `Bill Date`, `Branch`, `UOM`), and you confirm it by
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
| `units` | yes | the line quantity; a negative quantity is a return |
| `is_return` | no | `yes`/`no`, `true`/`false`, `1`/`0`, `return`/`sale`, or empty |
| `unit` | no | see [Units](#units) |
| `sell_price` | no | the line's unit price |
| `bill_id` | no | only counted in the report |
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
- **Known limit (censoring):** a stockout day also has no lines, so it looks exactly like a
  zero-sales day. Recorded sales are censored demand.

## Dataset identity

The dataset id is a SHA-256 over:

- the normalised daily content: rows sorted, dates and numbers in canonical form, and returns
  and units added only when any are present;
- the column mapping;
- the policy and the thresholds.

So:

- **Format:** a bill-line file and a daily file with the same daily content and mapping are the
  same dataset.
- **Line order:** reordering lines does not change the id.
- **Existing ids:** whole-unit files without returns get exactly the id they had before
  fractional units and returns were added.

## Stock files

CSV or `.xlsx`, read as above, with:

- `store_id`, `item_id` and `on_hand` (required);
- `on_order` (optional);
- `as_of_day` (optional, `YYYY-MM-DD`).

Every pair must be a series of the dataset. See [api.md](api.md#stock-import).

## Not supported yet

- incremental (append) imports;
- product catalogs and suppliers;
- automatic SKU matching or merging;
- multi-sheet imports;
- `.xls`;
- decimal commas.
