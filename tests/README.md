# Test data

Inventra does not generate synthetic shop data. Tests use the following sources.

## Real data

- **Online Retail II extract** (`tests/fixtures/online_retail_ii/`): real bill lines from a
  UK online retailer, CC BY 4.0. Used by the API tests that run forecasts, recommendations and
  exports, and by the CI container smoke test. See its README for the source, licence and
  exactly what was taken.
- **M5** (`data/processed/m5_panel_*.parquet`, git-ignored): the M5 tests, such as
  `tests/ingest/test_m5_bill_lines.py`, skip when the panel is absent. They therefore run only
  on a machine that has the Kaggle files, never in CI, because the M5 rules forbid redistributing
  the data.

## Hand-written fixtures

Files in `tests/ingest/fixtures/` are typed by hand. Each one is small and covers a specific
case: encodings, delimiters, Excel, date formats, timezones, returns, weighed items, and the
gap rules. `daily_2stores_20days.csv` is the complete daily file that the gap tests remove rows
from.

## Test noise in the statistical unit tests

Several unit tests draw random numbers with a fixed seed, for example
`np.random.default_rng(0)`. They feed known noise into the statistical code to check its
maths: that a filter settles, an interval covers, or a bootstrap is stable. This applies to the
Kalman, lead-time, simulation, comparison, segments, profiling, missing-day, study and sampling
tests.

This noise is test input only. It is never stored, imported or shown in the product, and it
does not stand in for shop data.

## Still to replace

`tests/conftest.py` builds `tiny_m5`, a small set of files in M5 format. Some of its series
follow fixed patterns and some are random. The data pipeline, feature, model and batch tests
use it. It will be replaced with fixed, documented test patterns in a separate change.
