# StockPredictor — Production + MLflow + Azure Design

**Date:** 2026-06-23
**Status:** Approved design (pending spec review)
**Author:** brainstorming session

## 1. Goal

Take the existing `StockPredictor.ipynb` Colab notebook (a stock price-direction
classifier) and turn it into a reproducible, deployable system:

1. Refactor the notebook into a proper Python package.
2. Integrate **MLflow** for experiment tracking, model packaging, and a model registry.
3. Deploy to **Azure** as a **managed online endpoint** via **Azure Machine Learning**
   (which hosts MLflow natively).

The user is learning MLflow, so the build is **phase-gated**: each phase is tested and
understood before the next begins.

### Reality check (explicit non-goal)

Stock direction models perform near coin-flip (~52–57% accuracy). "Production" here means
a **reproducible, deployed, testable pipeline** — not a profitable trading system. The
deployed model is for **paper-trading / experimentation only**. No real capital.

## 2. Locked decisions

| Decision | Choice |
|----------|--------|
| Production target | Full cloud deploy |
| Cloud platform | Azure (Azure ML) |
| Serving | Azure ML **managed online endpoint** (MLflow no-code deploy) |
| Endpoint input contract | **Raw OHLCV window in → signal out** (preprocessing bundled in model) |
| Build cadence | **Phase-gated** (P1→P2→P3→P4, test between each) |
| Packaging / deps | **uv** (`pyproject.toml` + lockfile) |
| MLflow tracking backend | Azure ML workspace |

## 3. Current state & defects found in the notebook

These must be fixed during refactor (P1):

1. **Broken ensemble.** Cells 6 and 8 reference `test_adv['ensemble_prob']`, but that
   column is **never created** anywhere. The RF+GBM+XGB ensemble is not actually built.
2. **Hardcoded Colab path** `/content/sample_data/...` — fails outside Colab.
3. **Scaler not persisted.** `StandardScaler` is refit inline; the pyfunc model expects
   pre-scaled input. In production nothing would scale the input → wrong predictions.
   The scaler must be bundled into the model artifact.
4. **Mislabeled metric.** `final_acc = accuracy_score(actuals, [1]*n)` over signal rows is
   **precision**, not accuracy. Report both, labeled correctly.
5. **MLflow logging is incomplete.** Logs only `final_model` (XGB) while naming the run
   `Triple_Ensemble_Consensus`; no model `signature`, no `input_example`, no pinned
   `pip_requirements` → the model will not reload cleanly in another environment.
6. **Duplicate cells** (15/17/19 are the same inference block).

## 4. Architecture

### 4.1 Repository structure

```
stockpredictor/
  pyproject.toml          # deps, pinned via uv lockfile
  config.yaml             # paths, CUTOFF, horizons, threshold, feature list, model params
  src/stockpred/
    __init__.py
    config.py             # load + validate config.yaml
    data.py               # load + clean CSV (configurable path, no Colab hardcode)
    features.py           # ALL feature engineering: indicators + lags + advanced
    model.py              # StockEnsembleModel(mlflow.pyfunc.PythonModel)
    train.py              # build features, fit ensemble, mlflow logging, register
    predict.py            # load model from registry/run, score new data
    azure.py              # workspace connection, model register, endpoint deploy
  tests/
    test_features.py      # leakage + shape + determinism checks
    test_model.py         # load -> predict contract test
  scripts/
    deploy_endpoint.py    # one-shot deploy helper
  docs/superpowers/specs/ # this design doc
```

**Design principle:** one module = one responsibility, explicit inputs/outputs, no shared
notebook globals. `features.py` is the keystone — **train and serve call the identical
function**, guaranteeing no train/serve skew.

### 4.2 Feature pipeline (`features.py`)

A single pure function `build_features(df_raw) -> (df_features, feature_columns)` that, per
symbol, computes:

- Base indicators: return, log_return, volume_change, volatility_20, SMA/EMA, RSI_14,
  MACD family, Bollinger, ATR_14, Stochastic, OBV.
- Stationarity ratios (price-relative).
- Lag features (rsi_14, volatility_20, return, macd_hist × 3 lags).
- Advanced features (rsi/macd velocity, distance-from-level, trend strength).

Rolling/EWM windows are **backward-looking only** → no future leakage. A test asserts this.

### 4.3 Model (`model.py`)

`StockEnsembleModel(mlflow.pyfunc.PythonModel)` bundles **everything** needed to go from
raw bars to a signal:

- The fitted `StandardScaler` (persisted with the model).
- The three fitted estimators: RandomForest, GradientBoosting, XGBoost.
- The decision `threshold` and the `feature_columns` list.

`predict(context, model_input)`:

1. Receive raw OHLCV bars (≥60 rows for one symbol).
2. Call `features.build_features(...)` (same code as training).
3. Apply the bundled scaler.
4. `ensemble_prob = mean(model.predict_proba[:,1] for each of the 3 models)`.
5. Return signal (`ensemble_prob >= threshold`) + `ensemble_prob` for the **latest** bar.

### 4.4 Serving contract

```
POST /score
{
  "symbol": "ABAT",
  "bars": [ { "date","open","high","low","close","adj_close","volume" }, ...  (>=60) ]
}

200 OK
{ "symbol": "ABAT", "signal": 1, "ensemble_prob": 0.61 }
```

Rationale: "raw bars in, signal out" keeps all preprocessing inside the model artifact, so
callers cannot drift from the training pipeline. Trade-off accepted: heavier artifact, and
caller must supply enough lookback history.

## 5. MLflow integration

Each `train.py` run records:

- **Params:** horizon, threshold, cutoff date, per-model hyperparameters, feature count,
  input data file hash (for data provenance).
- **Metrics:** accuracy, precision, trade count, backtest cumulative return vs benchmark
  (across the threshold sweep).
- **Artifacts:** feature-importance plot, backtest equity curve.
- **Model:** `mlflow.pyfunc.log_model(...)` **with** `signature`, `input_example`, and
  pinned `pip_requirements`.
- **Registry:** best run promoted to a named registered model; stage transitions
  `Staging → Production`.

P2 uses a local tracking store (`mlruns/`, `mlflow ui`). P3 switches the tracking URI to
the Azure ML workspace — same MLflow API, cloud-hosted backend + registry.

## 6. Phases (each with a test gate)

| Phase | Deliverable | Test gate (must pass before next phase) |
|-------|-------------|-----------------------------------------|
| **P1 Refactor** | Package, config, fixed ensemble, persisted scaler, unit tests | `uv run python -m stockpred train` runs end-to-end locally and reproduces baseline metrics; `tests/` pass |
| **P2 MLflow local** | MLflow tracking + pyfunc model with signature/input_example/requirements | `mlflow ui` shows the run; loading the logged model and scoring reproduces offline signals exactly |
| **P3 Azure MLflow** | Tracking URI → Azure ML workspace; model registered in Azure ML registry | Run + model appear in Azure ML Studio, versioned |
| **P4 Deploy** | Managed online endpoint with the registered model | `curl`/SDK call to the HTTPS endpoint returns a valid signal for a sample window |

## 7. Testing strategy

- **Unit:** feature no-leakage (shifting future rows must not change past features),
  feature determinism, model load→predict contract.
- **Integration:** train → log → load → score reproduces the offline-computed signals.
- **Endpoint smoke test:** POST a sample 60-bar window, assert HTTP 200 + schema-valid
  response.
- **Backtest** remains a **reported metric**, never a pass/fail gate.

## 8. Azure prerequisites (user to confirm/provide)

- An Azure subscription with billing enabled.
- An Azure ML **workspace** (+ resource group). Can be created via `az ml workspace create`
  as part of P3 if it does not exist.
- Local `az login` (interactive) for development; a service principal for any automation.
- Awareness that an online endpoint runs compute **continuously** → ongoing cost. Use the
  smallest instance, scale to 1, and delete the endpoint when not testing.

## 9. Out of scope (YAGNI)

- Live market-data ingestion / broker integration.
- Scheduled automatic retraining (could be a later Azure ML pipeline).
- CI/CD pipelines, multi-environment promotion automation.
- Model monitoring / drift detection in production.
- Any real-money trading.

## 10. Open questions / risks

- **Data source in production:** currently a single static CSV. Production input is assumed
  to be caller-supplied OHLCV windows; no automated data feed is built.
- **Endpoint cost:** managed online endpoints bill while running. Mitigation: smallest SKU,
  delete after testing, or revisit a batch endpoint if live latency is not needed.
- **Model value:** near coin-flip performance; deployment is for learning/paper-trading.
- **Repo is not yet a git repository.** Versioning the spec + code requires `git init`
  (to be confirmed with the user).

## 11. Pivot (2026-06-23): Azure → Hugging Face Spaces

**Reason:** the user has no credit card; Azure's free tier still requires one for identity, so
the Azure path (§6 P3/P4, §8) is blocked. Phases 1 and 2 are complete and merged regardless.

**Revised deploy target:** **Hugging Face Spaces** (free, no credit card — email/GitHub signup).
This **collapses old P3 + P4 into a single final phase**: there is no separate cloud-MLflow step
(MLflow tracking + registry remain local, as built in P2). The Space serves the model directly.

**Revised serving design:**
- **Interface:** a **Gradio UI** Space (HF auto-renders it). User picks a symbol from a dropdown;
  the app loads that symbol's recent bars, runs the pipeline, and shows BUY / NO-SIGNAL + probability.
- **Model in the Space:** serve the **lightweight joblib `StockEnsembleModel`** bundled with a copy
  of the `stockpred` package — NOT `mlflow.pyfunc.load_model`. Rationale: keeps the Space image small
  and cold-starts fast on the free CPU tier (no heavyweight `mlflow` serving dependency). MLflow
  remains the **local** system of record (registry/tracking from P2); the Space consumes the
  underlying model the registry points to.
- **Input contract unchanged in spirit:** raw OHLCV window per symbol → signal. The UI hides the
  window by bundling a trimmed `sample_bars.csv` (last ~100 bars per symbol) so the user need not
  paste 60+ rows by hand.

**Revised prerequisites (replace §8):** a free HuggingFace account + access token. No billing.

**Revised out-of-scope addition:** the Space is a public demo/paper-trading toy; no auth, no real
market feed, no real-money trading.
