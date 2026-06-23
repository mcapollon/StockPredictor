# StockPredictor Phase 2 (MLflow) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Wrap the existing Phase 1 training pipeline in MLflow — track each run's params/metrics/artifacts and log a self-contained `mlflow.pyfunc` model (bundling scaler + ensemble + feature pipeline) with a signature, input example, and pinned requirements, registered in a local model registry and viewable in `mlflow ui`.

**Architecture:** Keep Phase 1 modules intact. Refactor `run_training` to return a `TrainingResult` (model + metrics + an input example) so a thin tracking layer can log it. Add `serving.py` (the pyfunc wrapper) and `tracking.py` (the MLflow run). Threshold stays fixed from config — this phase is plumbing only, no modeling changes. Use a SQLite tracking backend (`sqlite:///mlflow.db`) because the MLflow **model registry requires a database-backed store** (the file store does not support registration).

**Tech Stack:** Phase 1 stack + `mlflow`, `matplotlib`. SQLite tracking/registry backend, local artifact store.

**Scope note:** Phase 2 of the spec `docs/superpowers/specs/2026-06-23-stockpredictor-production-mlflow-azure-design.md` (§5). Exit gate: `uv run python -m stockpred track` creates an MLflow run + registered model; the logged model reloads via `mlflow.pyfunc.load_model` and scores a raw-bars window; the run is visible in `mlflow ui`.

---

## File Structure

| File | Change | Responsibility |
|------|--------|----------------|
| `pyproject.toml` | Modify | Add `mlflow`, `matplotlib` deps |
| `src/stockpred/train.py` | Modify | `run_training` returns a `TrainingResult` dataclass (model + metrics + feature_cols + input_example) |
| `src/stockpred/__main__.py` | Modify | `train` uses `result.metrics`; add `track` subcommand |
| `src/stockpred/serving.py` | Create | `StockEnsemblePyfunc` — MLflow pyfunc wrapper, raw bars → signal |
| `src/stockpred/tracking.py` | Create | `track_training` — the MLflow run: log params/metrics/artifact + log+register pyfunc model |
| `tests/test_train.py` | Modify | Adapt to `TrainingResult` |
| `tests/test_serving.py` | Create | pyfunc load_context + predict contract |
| `tests/test_tracking.py` | Create | run logs, model reloads + scores, model registered |
| `.gitignore` | Modify | Add `mlflow.db` |
| `README.md` | Modify | MLflow usage |

---

## Task 1: Add MLflow dependencies

**Files:**
- Modify: `pyproject.toml`

- [ ] **Step 1: Add deps to `pyproject.toml`**

Change the `dependencies` list to include `mlflow` and `matplotlib`:

```toml
dependencies = [
    "pandas>=2.2",
    "numpy>=1.26",
    "scikit-learn>=1.5",
    "xgboost>=2.1",
    "pyyaml>=6.0",
    "joblib>=1.4",
    "mlflow>=2.15",
    "matplotlib>=3.8",
]
```

- [ ] **Step 2: Install + verify**

Run: `uv sync --extra dev`
Then: `uv run python -c "import mlflow, matplotlib; print(mlflow.__version__)"`
Expected: prints an MLflow version (e.g. `2.x` or `3.x`).

- [ ] **Step 3: Commit**

```bash
git add pyproject.toml uv.lock
git commit -m "chore: add mlflow and matplotlib deps"
```

---

## Task 2: Refactor `run_training` to return a `TrainingResult`

The tracking layer needs the fitted model and an input example, not just metrics. Return a structured result. This changes the Phase 1 contract, so the existing test and CLI are updated in the same task.

**Files:**
- Modify: `src/stockpred/train.py`
- Modify: `tests/test_train.py`
- Modify: `src/stockpred/__main__.py`

- [ ] **Step 1: Update the test `tests/test_train.py`**

Replace the whole file with:

```python
import joblib
import pandas as pd
from stockpred.config import Config
from stockpred.train import run_training, TrainingResult
from stockpred.model import StockEnsembleModel


def test_run_training_returns_result_and_saves_model(sample_csv, tmp_path):
    cfg = Config(
        data_path=str(sample_csv), cutoff="2017-09-01",
        horizons=[1, 3, 5, 7], target_horizon=1,
        threshold=0.575, random_state=42,
    )
    model_dir = tmp_path / "models"
    result = run_training(cfg, model_dir=model_dir)

    assert isinstance(result, TrainingResult)
    assert "accuracy" in result.metrics and "precision" in result.metrics
    assert 0.0 <= result.metrics["accuracy"] <= 1.0
    assert isinstance(result.model, StockEnsembleModel)
    assert result.feature_cols == result.model.feature_cols
    # input_example is a raw OHLCV window for one symbol, enough for features
    assert {"symbol", "date", "open", "high", "low", "close", "adj_close", "volume"} <= set(result.input_example.columns)
    assert len(result.input_example) >= 60
    assert result.input_example["symbol"].nunique() == 1

    saved = model_dir / "ensemble.joblib"
    assert saved.exists()
    loaded = joblib.load(saved)
    assert isinstance(loaded, StockEnsembleModel)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_train.py -v`
Expected: FAIL with `ImportError: cannot import name 'TrainingResult'`.

- [ ] **Step 3: Update `src/stockpred/train.py`**

Replace the whole file with:

```python
from dataclasses import dataclass
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score

from .config import Config
from .data import load_data
from .features import build_features, add_targets, split_by_cutoff
from .model import StockEnsembleModel


@dataclass
class TrainingResult:
    model: StockEnsembleModel
    metrics: dict
    feature_cols: list[str]
    input_example: pd.DataFrame


def run_training(cfg: Config, model_dir: str | Path) -> TrainingResult:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    target = f"target_{cfg.target_horizon}d"

    df = load_data(cfg.data_path)
    feats, cols = build_features(df)
    feats = add_targets(feats, horizons=cfg.horizons)
    feats = feats.dropna(subset=cols + [target])

    train_df, test_df = split_by_cutoff(feats, cfg.cutoff)

    model = StockEnsembleModel(feature_cols=cols, threshold=cfg.threshold,
                               random_state=cfg.random_state)
    model.fit(train_df, target=target)

    proba = model.predict_proba(test_df)
    signal = (proba >= cfg.threshold).astype(int)
    y_true = test_df[target].values

    acc = accuracy_score(y_true, (proba >= 0.5).astype(int))
    if signal.sum() > 0:
        prec = precision_score(y_true[signal == 1], signal[signal == 1], zero_division=0)
    else:
        prec = 0.0

    metrics = {
        "accuracy": float(acc),
        "precision": float(prec),
        "trade_count": int(signal.sum()),
        "test_rows": int(len(test_df)),
    }

    # A raw-OHLCV window for one symbol, used as the MLflow input example.
    last_symbol = df["symbol"].iloc[-1]
    input_example = df[df["symbol"] == last_symbol].tail(80).reset_index(drop=True)

    joblib.dump(model, model_dir / "ensemble.joblib")
    return TrainingResult(model=model, metrics=metrics, feature_cols=cols,
                          input_example=input_example)
```

- [ ] **Step 4: Update `src/stockpred/__main__.py`**

In the `train` branch, change `metrics = run_training(...)` to use the result:

Replace:
```python
    if args.command == "train":
        metrics = run_training(cfg, model_dir=model_dir)
        print("--- Training complete ---")
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
```
with:
```python
    if args.command == "train":
        result = run_training(cfg, model_dir=model_dir)
        print("--- Training complete ---")
        for k, v in result.metrics.items():
            print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_train.py tests/test_predict.py -v`
Expected: PASS. (`test_predict.py` calls `run_training` for its setup but ignores the return value, so it still works.)

- [ ] **Step 6: Commit**

```bash
git add src/stockpred/train.py src/stockpred/__main__.py tests/test_train.py
git commit -m "refactor: run_training returns TrainingResult for MLflow logging"
```

---

## Task 3: The pyfunc wrapper (`serving.py`)

**Files:**
- Create: `src/stockpred/serving.py`
- Test: `tests/test_serving.py`

- [ ] **Step 1: Write the failing test `tests/test_serving.py`**

```python
import types
import joblib
from stockpred.data import load_data
from stockpred.features import build_features, add_targets, split_by_cutoff
from stockpred.model import StockEnsembleModel
from stockpred.serving import StockEnsemblePyfunc


def _fit_and_dump(sample_csv, tmp_path):
    df = load_data(sample_csv)
    feats, cols = build_features(df)
    feats = add_targets(feats)
    feats = feats.dropna(subset=cols + ["target_1d"])
    train, _ = split_by_cutoff(feats, "2017-09-01")
    model = StockEnsembleModel(feature_cols=cols, random_state=42).fit(train, "target_1d")
    path = tmp_path / "ensemble.joblib"
    joblib.dump(model, path)
    return path


def test_pyfunc_load_context_and_predict(sample_csv, tmp_path):
    path = _fit_and_dump(sample_csv, tmp_path)
    pyf = StockEnsemblePyfunc()
    # mimic the MLflow context object: an attribute `artifacts` dict
    ctx = types.SimpleNamespace(artifacts={"ensemble": str(path)})
    pyf.load_context(ctx)

    raw = load_data(sample_csv)
    bars = raw[raw["symbol"] == "BBB"].tail(80)
    out = pyf.predict(None, bars)
    assert list(out.columns) == ["symbol", "signal", "ensemble_prob"]
    assert out.iloc[0]["symbol"] == "BBB"
    assert out.iloc[0]["signal"] in (0, 1)


def test_pyfunc_accepts_string_dates(sample_csv, tmp_path):
    path = _fit_and_dump(sample_csv, tmp_path)
    pyf = StockEnsemblePyfunc()
    pyf.load_context(types.SimpleNamespace(artifacts={"ensemble": str(path)}))

    raw = load_data(sample_csv)
    bars = raw[raw["symbol"] == "AAA"].tail(80).copy()
    bars["date"] = bars["date"].astype(str)  # JSON-style string dates from an HTTP request
    out = pyf.predict(None, bars)
    assert out.iloc[0]["signal"] in (0, 1)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_serving.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'stockpred.serving'`.

- [ ] **Step 3: Implement `src/stockpred/serving.py`**

```python
import joblib
import pandas as pd
import mlflow.pyfunc


class StockEnsemblePyfunc(mlflow.pyfunc.PythonModel):
    """MLflow wrapper around a fitted StockEnsembleModel.

    Input: raw OHLCV bars for ONE symbol (>=60 rows, columns
    symbol/date/open/high/low/close/adj_close/volume). `date` may be datetime or string.
    Output: one-row DataFrame {symbol, signal, ensemble_prob} for the latest bar.
    """

    def load_context(self, context):
        self.model = joblib.load(context.artifacts["ensemble"])

    def predict(self, context, model_input):
        df = model_input.copy()
        df["date"] = pd.to_datetime(df["date"])
        result = self.model.predict_from_raw_bars(df)
        return pd.DataFrame([result], columns=["symbol", "signal", "ensemble_prob"])
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_serving.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add src/stockpred/serving.py tests/test_serving.py
git commit -m "feat: add MLflow pyfunc wrapper (raw bars -> signal)"
```

---

## Task 4: The MLflow tracking run (`tracking.py`)

**Files:**
- Create: `src/stockpred/tracking.py`
- Test: `tests/test_tracking.py`

- [ ] **Step 1: Write the failing test `tests/test_tracking.py`**

```python
import mlflow
from stockpred.config import Config
from stockpred.data import load_data
from stockpred.tracking import track_training


def test_track_training_logs_registers_and_reloads(sample_csv, tmp_path):
    cfg = Config(
        data_path=str(sample_csv), cutoff="2017-09-01",
        horizons=[1, 3, 5, 7], target_horizon=1,
        threshold=0.575, random_state=42,
    )
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    out = track_training(
        cfg, model_dir=tmp_path / "models",
        tracking_uri=uri, experiment="test-exp",
        run_name="t1", register_as="test-ensemble",
    )
    assert out["run_id"]
    assert out["model_uri"].endswith("/model")

    # the logged run recorded params + metrics
    mlflow.set_tracking_uri(uri)
    run = mlflow.get_run(out["run_id"])
    assert run.data.params["threshold"] == "0.575"
    assert "accuracy" in run.data.metrics

    # the model reloads and scores a raw-bars window
    loaded = mlflow.pyfunc.load_model(out["model_uri"])
    raw = load_data(sample_csv)
    bars = raw[raw["symbol"] == "AAA"].tail(80)
    pred = loaded.predict(bars)
    assert "signal" in pred.columns

    # the model was registered
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    versions = client.search_model_versions("name='test-ensemble'")
    assert len(versions) >= 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_tracking.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'stockpred.tracking'`.

- [ ] **Step 3: Implement `src/stockpred/tracking.py`**

```python
from pathlib import Path
import tempfile
import joblib
import pandas as pd
import mlflow
import mlflow.pyfunc
from mlflow.models import infer_signature

from .config import Config
from .train import run_training
from .serving import StockEnsemblePyfunc

PIP_REQUIREMENTS = [
    "pandas>=2.2",
    "numpy>=1.26",
    "scikit-learn>=1.5",
    "xgboost>=2.1",
    "joblib>=1.4",
    "mlflow>=2.15",
]


def track_training(
    cfg: Config,
    model_dir: str | Path,
    tracking_uri: str = "sqlite:///mlflow.db",
    experiment: str = "stock-direction",
    run_name: str = "ensemble",
    register_as: str = "stock-direction-ensemble",
) -> dict:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)

    result = run_training(cfg, model_dir=model_dir)
    model = result.model

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_param("cutoff", cfg.cutoff)
        mlflow.log_param("target_horizon", cfg.target_horizon)
        mlflow.log_param("threshold", cfg.threshold)
        mlflow.log_param("random_state", cfg.random_state)
        mlflow.log_param("n_features", len(result.feature_cols))
        mlflow.log_param("models", "rf+gbm+xgb")

        for k, v in result.metrics.items():
            mlflow.log_metric(k, float(v))

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)

            # artifact: feature importances (from the XGB member)
            importances = pd.DataFrame({
                "feature": result.feature_cols,
                "xgb_importance": model.models["xgb"].feature_importances_,
            }).sort_values("xgb_importance", ascending=False)
            csv_path = td / "feature_importance.csv"
            importances.to_csv(csv_path, index=False)
            mlflow.log_artifact(str(csv_path))

            # bundle the fitted model and log it as a pyfunc
            ens_path = td / "ensemble.joblib"
            joblib.dump(model, ens_path)

            input_example = result.input_example
            output_example = pd.DataFrame([model.predict_from_raw_bars(input_example)])
            signature = infer_signature(input_example, output_example)

            mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=StockEnsemblePyfunc(),
                artifacts={"ensemble": str(ens_path)},
                signature=signature,
                input_example=input_example,
                pip_requirements=PIP_REQUIREMENTS,
                code_paths=["src/stockpred"],
                registered_model_name=register_as,
            )

        model_uri = f"runs:/{run.info.run_id}/model"
        return {"run_id": run.info.run_id, "model_uri": model_uri}
```

**Implementation notes for the engineer:**
- If MLflow is v3+ and raises on `artifact_path`, replace `artifact_path="model"` with `name="model"` (and keep `model_uri = f"runs:/{run.info.run_id}/model"`).
- `infer_signature` may emit a warning about the datetime `date` column or about integer columns containing nulls — a warning is fine; only a raised error is a failure. If it raises on the datetime column, convert `input_example["date"]` to `str` before `infer_signature` and before passing as `input_example` (the pyfunc already parses string dates).
- The test writes MLflow artifacts under `./mlartifacts` (already gitignored).

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_tracking.py -v`
Expected: PASS (1 passed). Takes ~20s (fits the ensemble once).

- [ ] **Step 5: Commit**

```bash
git add src/stockpred/tracking.py tests/test_tracking.py
git commit -m "feat: add MLflow tracking run with pyfunc logging + registry"
```

---

## Task 5: CLI `track` subcommand

**Files:**
- Modify: `src/stockpred/__main__.py`
- Modify: `.gitignore`
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write the failing test `tests/test_cli.py`**

```python
import subprocess
import sys


def test_cli_track_help_lists_subcommand():
    out = subprocess.run(
        [sys.executable, "-m", "stockpred", "--help"],
        capture_output=True, text=True,
    )
    assert "track" in out.stdout
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_cli.py -v`
Expected: FAIL (assertion error — `track` not yet in help output).

- [ ] **Step 3: Add the `track` subcommand to `src/stockpred/__main__.py`**

After the `p_pred` parser block, add:

```python
    p_track = sub.add_parser("track", help="Train and log the run to MLflow")
    p_track.add_argument("--config", default="config.yaml")
    p_track.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    p_track.add_argument("--experiment", default="stock-direction")
    p_track.add_argument("--run-name", default="ensemble")
    p_track.add_argument("--register-as", default="stock-direction-ensemble")
```

And after the `elif args.command == "predict":` block, add:

```python
    elif args.command == "track":
        from .tracking import track_training
        out = track_training(
            cfg, model_dir=model_dir,
            tracking_uri=args.tracking_uri,
            experiment=args.experiment,
            run_name=args.run_name,
            register_as=args.register_as,
        )
        print("--- Logged to MLflow ---")
        print(f"run_id: {out['run_id']}")
        print(f"model_uri: {out['model_uri']}")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_cli.py -v`
Expected: PASS.

- [ ] **Step 5: Add `mlflow.db` to `.gitignore`**

Under the `# MLflow local store` section, add a line:

```
mlflow.db
```

- [ ] **Step 6: Commit**

```bash
git add src/stockpred/__main__.py tests/test_cli.py .gitignore
git commit -m "feat: add `track` CLI subcommand for MLflow logging"
```

---

## Task 6: End-to-end MLflow run (exit gate)

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Run the full test suite**

Run: `uv run pytest -q`
Expected: ALL tests pass.

- [ ] **Step 2: Track a real run**

Run: `uv run python -m stockpred track --config config.yaml`
Expected: prints `run_id` and `model_uri`. Creates `mlflow.db` and `mlartifacts/`. Takes a few minutes (real ensemble fit).

- [ ] **Step 3: Verify reload + score from the registry**

Run:
```bash
uv run python -c "
import mlflow
mlflow.set_tracking_uri('sqlite:///mlflow.db')
m = mlflow.pyfunc.load_model('models:/stock-direction-ensemble/latest')
from stockpred.data import load_data
df = load_data('Data/batch_100_seed1_2026-06-19T20-40-31.csv')
bars = df[df['symbol']=='ABAT'].tail(80)
print(m.predict(bars))
"
```
Expected: prints a one-row DataFrame with `symbol`, `signal`, `ensemble_prob`. This proves the registered model reloads with its bundled preprocessing and scores raw bars — no training code needed.

- [ ] **Step 4: Note how to open the UI**

The MLflow UI is a long-running server — the user runs it manually:
```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Then open http://127.0.0.1:5000 — the run shows params, metrics, the `feature_importance.csv` artifact, and the registered model under **Models**.

- [ ] **Step 5: Update `README.md`**

Add this section before `## Roadmap`:

```markdown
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
```

- [ ] **Step 6: Commit**

```bash
git add README.md
git commit -m "docs: document MLflow tracking workflow"
```

---

## Self-Review Notes

- **Spec coverage (§5):** params (cutoff/horizon/threshold/random_state/n_features/models) → Task 4; metrics (accuracy/precision/trade_count/test_rows) → Task 4; artifact (feature importances) → Task 4; pyfunc model **with signature + input_example + pinned pip_requirements** → Tasks 3–4; registry → Task 4 (`registered_model_name`, SQLite backend); `mlflow ui` → Task 6. Backtest-curve artifact intentionally deferred (YAGNI for plumbing phase). Threshold stays fixed (Phase 2 scope decision).
- **Placeholder scan:** none — every step has full code/commands.
- **Type consistency:** `run_training → TrainingResult{model, metrics, feature_cols, input_example}` (Task 2) consumed identically in Task 4; `StockEnsemblePyfunc.load_context/predict` (Task 3) used in Task 4 and the exit gate; `track_training(...) -> {run_id, model_uri}` consumed in Task 5 CLI and the test. `predict_from_raw_bars` returns `{symbol, signal, ensemble_prob}` (Phase 1) — matches the pyfunc output columns.
- **Cross-phase risk noted:** `code_paths=["src/stockpred"]` is a project-root-relative path; the `track` command and tests must be run from the repo root (they are). Phase 4 (Azure) revisits packaging so the model carries its code into the container.
