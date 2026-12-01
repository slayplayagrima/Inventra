# Data

## Layout

```text
data/
  raw/m5/      original Kaggle files, never edited
  interim/     intermediate outputs of the data pipeline
  processed/   model-ready datasets
```

All three directories are git-ignored. Nothing under them is ever committed.

## Getting the M5 files

Download `m5-forecasting-accuracy.zip` from the
[Kaggle competition page](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)
(this requires accepting the competition rules). Then unzip only the files Inventra uses:

```bash
unzip m5-forecasting-accuracy.zip calendar.csv sales_train_evaluation.csv sell_prices.csv -d data/raw/m5
```

See [docs/data-card.md](../docs/data-card.md) for what each file contains.

## Low-memory note (8 GB Macs)

Never load the full `sales_train_evaluation.csv` or `sell_prices.csv` into pandas at once. The
`inventra-data prepare` command streams both files in chunks, filters them early and stores
compact dtypes. With the default config, its measured peak memory was about 0.7 GB. See
[docs/data-pipeline.md](../docs/data-pipeline.md).
