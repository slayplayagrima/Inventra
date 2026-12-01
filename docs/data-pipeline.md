# Data pipeline

`inventra-data prepare` turns the three raw M5 CSV files into one versioned daily panel in
Parquet, plus a JSON manifest. The code lives in `src/inventra/data/`.

## Running it

```bash
uv run inventra-data prepare
uv run inventra-data prepare --n-series 200 --stores CA_1,TX_1 --seed 7 --data-dir ./data
```

Inputs are read from `<data-dir>/raw/m5/` (see [data/README.md](../data/README.md)). Outputs go
to `<data-dir>/processed/`. A missing file or invalid data exits with code 1 and a message that
names the file, the column and the problem. An invalid option exits with code 2.

The data directory and log level can also be set with `INVENTRA_DATA_DIR` and
`INVENTRA_LOG_LEVEL`, either in the environment or in a local `.env` file.

## Transformations, in order

1. **Checksums.** SHA-256 of each input file, read in 1 MB blocks.
2. **Calendar** (`m5_io.read_calendar`). The header must match exactly. `date` is parsed to
   `datetime64[ns]` and `d_num` (int16) is taken from `d`. Small ints are downcast (`wday`,
   `month` and the SNAP columns to int8, `wm_yr_wk` to int32). The schema checks value ranges,
   unique days, and dates and day numbers that both advance by exactly one.
3. **Sales header** (`m5_io.read_sales_header`). The header must be exactly `id, item_id,
   dept_id, cat_id, store_id, state_id` followed by contiguous `d_1 .. d_N`.
4. **Pass 1: profiling** (`profiling.py`). The sales file is streamed in chunks of
   `chunk_rows` rows. Each chunk is validated, then filtered to the configured stores, and each
   series is profiled on days `1 .. profile_end_day` only.
5. **Sampling** (`sampling.py`). A stratified sample of `n_series` ids is drawn.
6. **Pass 2: selection.** The sales file is streamed again, keeping only the sampled rows.
7. **Prices** (`m5_io.read_prices`). `sell_prices.csv` is streamed in 500,000-row chunks.
   Every chunk is checked, then filtered to the sampled (store, item) pairs.
8. **Panel** (`panel.py`). Wide sales are melted to one row per (series, day). Each row gets
   `date` and `wm_yr_wk` from `d_num`, the four event columns as categoricals, `snap` from the
   row's own state's SNAP column, and `sell_price` left-joined on (store_id, item_id,
   wm_yr_wk). The panel is sorted by `id` then `date` and checked for a complete, gap-free day
   range that is the same for every series.
9. **Availability flags** (`availability.py`). These are described below.
10. **Validation and output.** The panel schema is checked and the outputs are written
    atomically: each goes to a temporary file in the output directory and is then renamed.

## Dtypes and memory

The sales and price files are never loaded into a single DataFrame. Day columns are parsed as
float32, so missing, negative, non-integer and out-of-range values can be reported with their
column name, then stored as int16. Id columns are categorical. A 2,000-row sales chunk with
1,941 day columns uses about 15 MB.

| Column | Dtype |
| --- | --- |
| `id`, `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id` | category |
| `d_num` | int16 |
| `date` | datetime64[ns] |
| `wm_yr_wk` | int32 |
| `sales` | int16 (never modified) |
| `event_name_1`, `event_type_1`, `event_name_2`, `event_type_2` | category (nullable) |
| `snap` | int8 |
| `sell_price` | float32 (null when the week has no price) |
| `is_prelaunch`, `is_unpriced`, `is_probable_stockout`, `is_unavailable` | bool |

## Profiling and sampling

Each series gets a Syntetos-Boylan classification computed on days `1 .. profile_end_day`:

- **ADI** is the number of days from the first sale to `profile_end_day` (inclusive), divided
  by the number of sale days.
- **CV²** is the squared coefficient of variation of the non-zero sale sizes.
- **Patterns:**
  - smooth: ADI < 1.32 and CV² < 0.49
  - erratic: ADI < 1.32 and CV² >= 0.49
  - intermittent: ADI >= 1.32 and CV² < 0.49
  - lumpy: ADI >= 1.32 and CV² >= 0.49

Series with fewer than two sales in the window are labelled `insufficient` and excluded from
sampling. The manifest records how many there were.

**Why profiling stops at day 1773.** The default is 1941 - 6 × 28 = 1773, the last day before
the first planned backtest origin. Sampling depends on the profiles, so if profiling looked
past that day, the choice of series would leak information about the evaluation periods. A test
changes every value after `profile_end_day` and checks that the profiles do not change.

**Allocation.** Every store × category × pattern stratum gets an equal share of `n_series`,
capped at its size. The shortfall from small strata is passed on to strata that still have
spare series until the target is met. A remainder smaller than the number of open strata goes to
a seeded random subset of them. Equal allocation is deliberate: it keeps rare patterns well
represented. As a result, the sample's pattern mix is not the population's. All randomness
comes from `numpy.random.default_rng(seed)`, so the same inputs and seed give the same ids.

## Availability flags

M5 has no stock levels, so a zero can mean no demand or an empty shelf. The flags mark days
where a zero is probably not a demand signal. They never change `sales`.

- `is_prelaunch`: before the series' first non-zero sale.
- `is_unpriced`: `sell_price` is missing.
- `is_probable_stockout`: every day of a post-launch zero run of length L >= `stockout_min_run`
  (7), when the series' share of selling days p over the `rate_window_days` (56) post-launch days
  strictly before the run gives (1 - p)^L < `stockout_prob_threshold` (0.001). A run with no
  prior post-launch day, or with p = 0, is not flagged.
- `is_unavailable`: any of the three.

**Limits.** This is a heuristic with no ground truth. It treats sale days as independent, which
ignores weekly seasonality and promotions. It can flag a genuine collapse in demand (for
example a delisted item at the end of its history), and it can miss short stockouts.

**Leakage rule.** The stockout flag looks at the length of the whole zero run, including days
after any forecast origin that falls inside the run. It may only be used to mask evaluation
targets and training rows, and never as a model feature. Step 3 enforces this.

## Versioning and manifest

The dataset hash is the SHA-256 of the canonical JSON of the pipeline config and the input
checksums. Outputs are named `m5_panel_<first 12 hex chars>.parquet` (pyarrow, zstd) and
`m5_panel_<hash12>.manifest.json`. The same inputs and config always give the same names and
byte-identical Parquet. Any change produces a new version instead of overwriting the old one.

The manifest holds:

- the full hash, the config, and each input's name, size and SHA-256;
- `n_series` and `n_days`, the date range, and the series profiled;
- the insufficient series excluded;
- counts by store, category, pattern and store × category × pattern;
- the rate of each flag;
- the row count, and the Parquet file's name, size and SHA-256.

`created_at` is recorded but not part of the hash.
