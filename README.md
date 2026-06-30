# StockPredictor

Stock price-direction predictor — production pipeline.

**Phase 1 (this repo): refactor.** The original `StockPredictor.ipynb` Colab notebook is
converted into a reproducible `uv`-managed Python package: a shared feature pipeline, an
actually-built RF+GBM+XGB ensemble with a persisted scaler, and a `train`/`predict` CLI.

> **Reality check:** daily price-direction accuracy is near coin-flip (~0.50–0.57). This is a
> learning / paper-trading pipeline, **not** a trading recommendation. No real capital.

## Setup

```bash
uv sync --extra dev
```

## Train

Fits the ensemble on the configured data and saves it to `models/ensemble.joblib`.

```bash
uv run python -m stockpred train --config config.yaml
```

Prints `accuracy`, `precision`, `trade_count`, `test_rows`.
- **accuracy** — directional correctness over all test rows (`prob >= 0.5`).
- **precision** — of the bars we actually signal Buy (`prob >= threshold`), the fraction that rose.

## Predict (latest signal for one symbol)

```bash
uv run python -m stockpred predict --config config.yaml --symbol ABAT
```

Takes the latest ~80 bars for the symbol, recomputes features with the *same* pipeline used
in training, and returns `{symbol, signal, ensemble_prob}` for the most recent bar.

## Test

```bash
uv run pytest
```

## Layout

```
config.yaml             # data path, cutoff date, horizons, threshold, random_state, model_dir
src/stockpred/
  config.py             # load + validate config.yaml
  data.py               # load + clean the OHLCV CSV
  features.py           # indicators + ratios + lags + advanced + targets + split (pure)
  model.py              # StockEnsembleModel: scaler + RF + GBM + XGB + threshold
  train.py              # load -> features -> split -> fit -> evaluate -> persist
  predict.py            # load saved model, score a raw-bars window
  serving.py            # StockEnsemblePyfunc: MLflow pyfunc wrapper (raw bars -> signal)
  tracking.py           # MLflow run: log params/metrics/artifact + log+register pyfunc
  __main__.py           # CLI (train / predict / track)
tests/                  # TDD suite incl. a no-future-leakage guard
```

## Configuration

Edit `config.yaml`:

| Key | Meaning |
|-----|---------|
| `data_path` | Path to the OHLCV CSV |
| `cutoff` | Train/test boundary date (train `<`, test `>=`) |
| `horizons` | Target horizons in days (label = price up after N days) |
| `target_horizon` | Which horizon to train on |
| `threshold` | Buy-signal conviction threshold on `ensemble_prob` |
| `random_state` | Seed for reproducibility |
| `model_dir` | Where `ensemble.joblib` is written |

## MLflow (Phase 2)

Train and log a tracked run (params, metrics, feature-importance artifact, and a
self-contained pyfunc model) to a local SQLite-backed MLflow store, registered as
`stock-direction-ensemble`:

```bash
uv run python -m stockpred track --config config.yaml
```

Browse runs and registered models:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
# open http://127.0.0.1:5000
```

Load the registered model anywhere (preprocessing is bundled — pass raw OHLCV bars):

```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.pyfunc.load_model("models:/stock-direction-ensemble/latest")
model.predict(raw_bars_df)   # -> {symbol, signal, ensemble_prob}
```

> A SQLite backend (`sqlite:///mlflow.db`) is used instead of the plain `mlruns/` file
> store because the **model registry requires a database-backed store**.

## Deploy: Hugging Face Space (Phases 3–4)

Build the Space assets (trained model + package copy), then run the Gradio app locally.
Type **any** ticker — recent bars are fetched live via yfinance and scored:

```bash
uv run python -m stockpred train --config config.yaml        # if not already trained
uv run python -m stockpred export-space --out deploy
uv run python deploy/app.py                                   # http://127.0.0.1:7860 — verdict + price chart
```

Deploy to a free public Space (needs a HuggingFace account + write token — no credit card):

```bash
uv run huggingface-cli login    # paste your write token
uv run python -c "
from huggingface_hub import create_repo, upload_folder
repo = 'mcapollon/stock-direction-predictor'
create_repo(repo, repo_type='space', space_sdk='gradio', exist_ok=True)
upload_folder(folder_path='deploy', repo_id=repo, repo_type='space',
              ignore_patterns=['__pycache__', '*.pyc'])
print('https://huggingface.co/spaces/' + repo)
"
```

HF builds the Space (a few minutes); the UI then loads at the printed URL. The 133 MB model
uploads via the Hub's large-file handling.

## Roadmap

- **Phase 1 (done):** reproducible package + CLI + tests.
- **Phase 2 (done):** MLflow — experiment tracking + a `pyfunc` model bundling preprocessing + registry.
- **Phase 3 (done):** deploy as a public Gradio app on **Hugging Face Spaces**.
  - *(Azure ML was the original target but requires a credit card; swapped for HF Spaces — free, no card.
    MLflow tracking/registry remain local.)*
- **Phase 4 (done):** live any-symbol predictions — type any ticker, fetched on demand via yfinance.
- **Phase 5 (done):** richer result — plain-language verdict + 6-month price chart.

See `docs/superpowers/specs/2026-06-23-stockpredictor-production-mlflow-azure-design.md`.
