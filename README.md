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
| 3 | Baseline forecasters (Croston, SBA, TSB; negative-binomial intervals; per-segment tuning; [results](docs/results/baselines.md)) | Implemented, tested locally |
| 4 | Kalman filter (LL, LL+S7, LLT; retained under the agreed rule, [results](docs/results/kalman.md)) | Implemented, tested locally |
| 5 | LightGBM and leakage-safe features (retained for smooth series only; [results](docs/results/lightgbm.md)) | Implemented, tested locally |
| 6 | DeepAR (optional) | Planned |
| 7 | Inventory optimisation (lead-time calibration, order-up-to policy, SIMULATED replay; [results](docs/results/inventory.md); windows W = 7 to 35 with held-out checks, [results](docs/results/calibration-windows.md)) | Implemented, tested locally |
| 8 | Full-stack application (7a: database and batch serving, [docs](docs/serving.md); 7b-lite: import/export API, [docs](docs/api.md); retailer web app in React + Vite + TypeScript, served by the API, [docs](docs/ui.md)) | Implemented, tested locally |
| 9 | Visual stock-taking (SAM 3) | Planned |
| 10 | Invoice extraction | Planned |
| 11 | Deployment (container and private Hugging Face Space guide written, [deploy/huggingface](deploy/huggingface/README.md); not deployed) | Planned |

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
folds. To add Croston, SBA and TSB, tune them on the tuning folds and write the comparison
report:

```bash
uv run python -m inventra.evaluation.backtest \
  --models naive,seasonal_naive,croston,sba,tsb --tune --report docs/results/baselines.md
```

See [docs/evaluation.md](docs/evaluation.md) and the measured results in
[docs/results/baselines.md](docs/results/baselines.md).

### Current model status

- **Default model:** Kalman (local level + weekly seasonal) is the default forecaster for
  every segment.
- **LightGBM:** an opt-in candidate for smooth series only. Its advantage there is modest
  (MASE 0.757 vs 0.772), and it shows no clear difference elsewhere (worse on intermittent
  series).
- **Features:** about 90% of LightGBM's split gain comes from long rolling-average features,
  not calendar, event or price effects.
- **Bands:** daily quantile bands from any model are **not inventory-ready**, especially for
  intermittent demand.
- **Tuning:** low tuning sensitivity across the four tested LightGBM configurations is not
  evidence of global optimality.
- **Deployment:** SciPy is a runtime dependency (via lightgbm); deployment compatibility is
  still to be checked.
- **Scope:** all measured results apply to the current 500-series sample and its six test
  folds.

Details: [docs/evaluation.md](docs/evaluation.md#interpretation-and-limits-of-the-step-5-results).

## Inventory recommendations

```bash
uv run python -m inventra.inventory.study \
  --panel data/processed/m5_panel_<hash12>.parquet --report docs/results/inventory.md
```

This calibrates lead-time demand uncertainty on the tuning folds, validates it on the test
folds and replays the order-up-to policy over 168 days. **Inventory outcomes are simulated**;
daily forecast bands are never used as safety stock. See [docs/inventory.md](docs/inventory.md).

## Batch serving

```bash
uv run inventra-batch --database-url sqlite:///data/inventra.db all \
  --panel data/processed/m5_panel_<hash12>.parquet \
  --calibration artifacts/inventory_calibration_<hash12>.json
```

This loads the validated panel into the product database and writes immutable, atomic model runs:
calibration, Kalman forecasts and order-up-to recommendations, each with provenance. Stock is
deterministic demo stock labelled "demo-simulated". See [docs/serving.md](docs/serving.md).

## API

```bash
INVENTRA_API_KEY=<a long random string> uv run inventra-api
```

This serves the import/export API on port 8000, with interactive docs at `/docs`. Clients upload
sales (with a required missing-day policy) and stock counts, run a background forecast job and
download the order list and forecasts as CSV. Absent days are never silently treated as zero
demand. Recommendations on data other than the M5 benchmark sample are labelled `transferred`
(uncertainty not validated on that data). See [docs/api.md](docs/api.md).

## Data

The data layout and download steps are in [data/README.md](data/README.md). Dataset details
and limitations are in [docs/data-card.md](docs/data-card.md).

## License

Apache-2.0. See [LICENSE](LICENSE).
