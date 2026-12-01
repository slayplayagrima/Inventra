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
- Number of series in `sales_train_evaluation.csv`: to be verified in Step 1.
- Day range covered by `sales_train_evaluation.csv`: to be verified in Step 1.

## Known limitations

- There are no stock or inventory levels. Stockouts must be inferred; inferred stockouts are
  marked, not imputed.
- Prices are weekly, not daily.

## Licence and use

Use is governed by the Kaggle competition rules. Raw files are never committed or redistributed.
Check the rules before publishing any derived outputs.
