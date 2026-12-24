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

## Getting Online Retail II (test fixture source)

The test fixture `tests/fixtures/online_retail_ii/lines.csv` is extracted from the UCI Online
Retail II workbook (CC BY 4.0). You only need the workbook to rebuild or check the extract:

```bash
mkdir -p data/raw/online_retail_ii
curl -fL -o data/raw/online_retail_ii/online_retail_ii.zip "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
unzip data/raw/online_retail_ii/online_retail_ii.zip -d data/raw/online_retail_ii
uv run python scripts/make_retail_fixture.py data/raw/online_retail_ii/online_retail_II.xlsx --check
```

## Low-memory note (8 GB Macs)

Never load the full `sales_train_evaluation.csv` or `sell_prices.csv` into pandas at once. The
`inventra-data prepare` command streams both files in chunks, filters them early and stores
compact dtypes. With the default config, its measured peak memory was about 0.7 GB. See
[docs/data-pipeline.md](../docs/data-pipeline.md).
