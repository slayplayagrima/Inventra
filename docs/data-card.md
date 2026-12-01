# Data card: M5 Forecasting - Accuracy

## Source

- Dataset: M5 Forecasting - Accuracy (Kaggle competition)
- URL: https://www.kaggle.com/competitions/m5-forecasting-accuracy/data
- Scope: Walmart stores in California, Texas and Wisconsin

## Files

| File | Uncompressed size | Used |
| --- | --- | --- |
| `calendar.csv` | 0.1 MB | Yes |
| `sales_train_evaluation.csv` | 121.7 MB | Yes |
| `sell_prices.csv` | 203.4 MB | Yes |
| `sales_train_validation.csv` | n/a | No |
| `sample_submission.csv` | n/a | No |

## Coverage

- Calendar: 2011-01-29 to 2016-06-19 (1,969 days).
- Number of series in `sales_train_evaluation.csv`: 30,490 (30,491 lines including the header).
- Day range covered by `sales_train_evaluation.csv`: `d_1` to `d_1941`, which is 2011-01-29 to
  2016-05-22 (1,941 days). The last 28 calendar days have no sales.

## Prepared panel (default config, measured in Step 1)

Measured on the default configuration: stores CA_1, TX_1 and WI_1, 500 series, seed 42 and
`profile_end_day` 1773. Dataset hash prefix: `9a763a079358`.

- Series in the three stores: 9,147. Of these, 8 had fewer than two sales by day 1773 and were
  excluded as "insufficient".
- Sampled series: 500 (CA_1 167, TX_1 161, WI_1 172; FOODS 188, HOBBIES 129, HOUSEHOLD 183;
  smooth 109, erratic 108, intermittent 143, lumpy 140). This is equal allocation per stratum,
  not the population mix.
- Panel: 970,500 rows (500 series x 1,941 days), 2011-01-29 to 2016-05-22, 2,982,939 bytes as
  zstd Parquet.
- Share of panel rows flagged: pre-launch 18.55%, unpriced 18.44%, probable stockout 8.17%,
  any of these (unavailable) 26.71%.

## Known limitations

- There are no stock or inventory levels. Stockouts must be inferred; inferred stockouts are
  marked, not imputed.
- Prices are weekly, not daily.

## Licence and use

Use is governed by the Kaggle competition rules. Raw files are never committed or redistributed.
Check the rules before publishing any derived outputs.
