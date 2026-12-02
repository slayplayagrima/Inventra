# Inventra

Inventra is a forecasting-to-replenishment toolkit for small retailers. It compares demand
forecasting methods (seasonal naive, Croston/TSB, a Kalman filter, a global LightGBM model and
DeepAR) under rolling-origin backtests, then turns calibrated forecasts into reorder decisions.

## Status

| Step | Scope | Status |
| --- | --- | --- |
| 0 | Foundations | Implemented, tested locally |
| 1 | Data pipeline | Implemented, tested locally |
| - | Research review ([research/](research/)) | Written |
| 2 | Backtest harness (folds, per-fold masks and segments, metrics, naive and seasonal-naive references) | Implemented, tested locally |
| 3 | Intermittent-demand baselines and leakage-safe features | Planned |
| 4 | Kalman filter | Planned |
| 5 | LightGBM | Planned |
| 6 | DeepAR (optional) | Planned |
| 7 | Inventory optimisation and explanations | Planned |
| 8 | Full-stack application | Planned |
| 9 | Visual stock-taking (SAM 3) | Planned |
| 10 | Invoice extraction | Planned |
| 11 | Deployment | Planned |

## Setup (8 GB Mac)

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Create the environment (uv fetches a project-local Python 3.12):

   ```bash
   uv sync
   ```

3. Install the git hooks:

   ```bash
   uv run pre-commit install
   ```

4. Run the checks:

   ```bash
   uv run pytest
   uv run ruff check .
   uv run mypy
   ```

## Prepare the data

Unzip the M5 files as described in [data/README.md](data/README.md), then run:

```bash
uv run inventra-data prepare
```

This writes a versioned daily panel, its demand-segment files and its manifest to
`data/processed/`. Options, the transformations and the availability flags are documented in
[docs/data-pipeline.md](docs/data-pipeline.md).

## Backtest harness

```bash
uv run python -m inventra.evaluation.backtest --folds test
```

This runs the naive and seasonal-naive reference baselines over the six rolling-origin test
folds. Its output is a harness check, not a model comparison. See
[docs/evaluation.md](docs/evaluation.md).

## Data

The data layout and download steps are in [data/README.md](data/README.md). Dataset details
and limitations are in [docs/data-card.md](docs/data-card.md).

## License

Apache-2.0. See [LICENSE](LICENSE).
