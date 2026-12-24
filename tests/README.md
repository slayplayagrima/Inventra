# Test data

Inventra does not generate synthetic shop data. Tests use the following sources.

## Real data

- **Online Retail II extract** (`tests/fixtures/online_retail_ii/`): real bill lines from a
  UK online retailer, CC BY 4.0. Used by the API tests that run forecasts, recommendations and
  exports, and by the CI container smoke test. `items.csv` lists the extract's six products
  with their real descriptions, for the catalog tests. See its README for the source, licence
  and exactly what was taken.
- **M5** (`data/processed/m5_panel_*.parquet`, git-ignored): the M5 tests, such as
  `tests/ingest/test_m5_bill_lines.py`, skip when the panel is absent. They therefore run only
  on a machine that has the Kaggle files, never in CI, because the M5 rules forbid redistributing
  the data.

## Hand-written fixtures

Files in `tests/ingest/fixtures/` are typed by hand. Each one is small and covers a specific
case: encodings, delimiters, Excel, date formats, timezones, returns, weighed items, and the
gap rules. `daily_2stores_20days.csv` is the complete daily file that the gap tests remove rows
from.

`tests/ingest/fixtures/catalog/` holds hand-written supply files (suppliers, supply terms, SKU
aliases, open orders and stock counts) for the Online Retail II items and store. The public
dataset has no supplier data, so these values (supplier names, pack sizes, MOQs, costs, lead
times, order numbers and counts) are **test values typed by hand, not real supplier terms**.
They are never loaded outside the tests and the CI smoke test.

`tests/conftest.py` builds `tiny_m5`, a small set of files in M5 format. The data pipeline,
feature, model and batch tests use it. Every value in it is typed in that file, with no random
numbers. Series that sell every day repeat a typed 14-day cycle. The intermittent and lumpy
series sell every 3rd or 4th day. The file's docstring gives each designed series' measured
demand class.

## Test noise in the statistical unit tests

Several unit tests draw random numbers with a fixed seed, for example
`np.random.default_rng(0)`. They feed known noise into the statistical code to check its
maths: that a filter settles, an interval covers, or a bootstrap is stable. This applies to the
Kalman, lead-time, simulation, comparison, segments, profiling, missing-day, study and sampling
tests.

This noise is test input only. It is never stored, imported or shown in the product, and it
does not stand in for shop data.
