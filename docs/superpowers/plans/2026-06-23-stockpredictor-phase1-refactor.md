# StockPredictor Phase 1 (Refactor) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert `StockPredictor.ipynb` into a reproducible `uv`-managed Python package with a fixed, actually-built ensemble and a persisted scaler, runnable via `uv run python -m stockpred train` / `predict`.

**Architecture:** `src/` layout. Pure feature pipeline shared by train and serve (`features.py`). A self-contained `StockEnsembleModel` (scaler + RF + GBM + XGB + threshold) that goes from raw OHLCV bars to a signal. Training persists the fitted model via `joblib`; no MLflow or Azure yet (those are Phase 2–4).

**Tech Stack:** Python 3.11, uv, pandas, numpy, scikit-learn, xgboost, pyyaml, joblib, pytest.

**Scope note:** This plan is Phase 1 of the design spec at `docs/superpowers/specs/2026-06-23-stockpredictor-production-mlflow-azure-design.md`. It deliberately stops before MLflow (Phase 2). Exit gate: `uv run python -m stockpred train` runs end-to-end and prints baseline metrics; `uv run pytest` passes.

---

## File Structure

| File | Responsibility |
|------|----------------|
| `pyproject.toml` | Project metadata + pinned deps (uv) |
| `config.yaml` | Paths, cutoff date, horizons, threshold, model hyperparams |
| `src/stockpred/__init__.py` | Package marker + version |
| `src/stockpred/config.py` | Load + validate `config.yaml` into a typed object |
| `src/stockpred/data.py` | Load + clean the OHLCV CSV |
| `src/stockpred/features.py` | All feature engineering (indicators, ratios, lags, advanced) + targets; pure functions shared by train & serve |
| `src/stockpred/model.py` | `StockEnsembleModel`: scaler + 3 estimators + threshold; raw-bars→signal |
| `src/stockpred/train.py` | Orchestrate load→features→split→fit→evaluate→save |
| `src/stockpred/predict.py` | Load saved model, score a raw-bars window |
| `src/stockpred/__main__.py` | CLI dispatch (`train` / `predict`) |
| `tests/conftest.py` | Synthetic OHLCV fixture |
| `tests/test_data.py` | Data loading/cleaning contract |
| `tests/test_features.py` | Feature determinism + no-leakage + expected columns |
| `tests/test_model.py` | Fit→predict contract; raw-bars→signal |

---

## Task 1: Project scaffold with uv

**Files:**
- Create: `pyproject.toml`
- Create: `src/stockpred/__init__.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[project]
name = "stockpred"
version = "0.1.0"
description = "Stock price-direction predictor — production pipeline"
requires-python = ">=3.11"
dependencies = [
    "pandas>=2.2",
    "numpy>=1.26",
    "scikit-learn>=1.5",
    "xgboost>=2.1",
    "pyyaml>=6.0",
    "joblib>=1.4",
]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/stockpred"]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
```

- [ ] **Step 2: Create package + test markers**

`src/stockpred/__init__.py`:
```python
__version__ = "0.1.0"
```

`tests/__init__.py`:
```python
```

- [ ] **Step 3: Install + verify the environment**

Run: `uv sync --extra dev`
Then: `uv run python -c "import stockpred; print(stockpred.__version__)"`
Expected: prints `0.1.0`

- [ ] **Step 4: Commit**

```bash
git add pyproject.toml src/stockpred/__init__.py tests/__init__.py
git commit -m "chore: scaffold uv project for stockpred package"
```

---

## Task 2: Config loading

**Files:**
- Create: `config.yaml`
- Create: `src/stockpred/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

`tests/test_config.py`:
```python
from pathlib import Path
from stockpred.config import load_config

def test_load_config_reads_fields(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "data_path: Data/sample.csv\n"
        "cutoff: '2022-01-01'\n"
        "horizons: [1, 3, 5, 7]\n"
        "target_horizon: 1\n"
        "threshold: 0.575\n"
        "random_state: 42\n"
    )
    cfg = load_config(cfg_file)
    assert cfg.cutoff == "2022-01-01"
    assert cfg.horizons == [1, 3, 5, 7]
    assert cfg.target_horizon == 1
    assert cfg.threshold == 0.575
    assert cfg.random_state == 42
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'stockpred.config'`

- [ ] **Step 3: Write minimal implementation**

`src/stockpred/config.py`:
```python
from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass
class Config:
    data_path: str
    cutoff: str
    horizons: list[int]
    target_horizon: int
    threshold: float
    random_state: int


def load_config(path: str | Path) -> Config:
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    return Config(
        data_path=raw["data_path"],
        cutoff=str(raw["cutoff"]),
        horizons=list(raw["horizons"]),
        target_horizon=int(raw["target_horizon"]),
        threshold=float(raw["threshold"]),
        random_state=int(raw["random_state"]),
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_config.py -v`
Expected: PASS

- [ ] **Step 5: Create the real `config.yaml`**

`config.yaml`:
```yaml
data_path: Data/batch_100_seed1_2026-06-19T20-40-31.csv
cutoff: '2022-01-01'
horizons: [1, 3, 5, 7]
target_horizon: 1
threshold: 0.575
random_state: 42
model_dir: models
```

- [ ] **Step 6: Commit**

```bash
git add config.yaml src/stockpred/config.py tests/test_config.py
git commit -m "feat: add config loading"
```

---

## Task 3: Data loading + cleaning

**Files:**
- Create: `src/stockpred/data.py`
- Create: `tests/conftest.py`
- Test: `tests/test_data.py`

- [ ] **Step 1: Create the synthetic OHLCV fixture**

`tests/conftest.py`:
```python
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_ohlcv():
    """Deterministic 2-symbol OHLCV frame, 200 business days each."""
    rng = np.random.default_rng(42)
    frames = []
    for sym in ["AAA", "BBB"]:
        dates = pd.date_range("2017-01-02", periods=200, freq="B")
        steps = rng.normal(0, 1, size=200).cumsum()
        close = 50 + steps + (10 if sym == "BBB" else 0)
        close = np.clip(close, 1, None)
        high = close + rng.uniform(0, 2, size=200)
        low = close - rng.uniform(0, 2, size=200)
        low = np.clip(low, 0.5, None)
        open_ = close + rng.normal(0, 0.5, size=200)
        volume = rng.integers(1e5, 1e6, size=200)
        frames.append(pd.DataFrame({
            "symbol": sym,
            "date": dates.strftime("%Y-%m-%dT00:00:00-05:00"),
            "open": open_, "high": high, "low": low,
            "close": close, "adj_close": close,
            "volume": volume, "dividends": 0.0, "stock_splits": 0.0,
        }))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def sample_csv(tmp_path, sample_ohlcv):
    path = tmp_path / "sample.csv"
    sample_ohlcv.to_csv(path, index=False)
    return path
```

- [ ] **Step 2: Write the failing test**

`tests/test_data.py`:
```python
import pandas as pd
from stockpred.data import load_data


def test_load_data_parses_and_sorts(sample_csv):
    df = load_data(sample_csv)
    assert {"symbol", "date", "adj_close", "volume"} <= set(df.columns)
    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    # tz stripped (naive)
    assert df["date"].dt.tz is None
    # sorted by symbol then date
    sub = df[df["symbol"] == "AAA"]
    assert sub["date"].is_monotonic_increasing


def test_load_data_missing_file_raises(tmp_path):
    import pytest
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "nope.csv")
```

- [ ] **Step 3: Run test to verify it fails**

Run: `uv run pytest tests/test_data.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'stockpred.data'`

- [ ] **Step 4: Write minimal implementation**

`src/stockpred/data.py`:
```python
from pathlib import Path
import pandas as pd


def load_data(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find data file: {path}")
    df = pd.read_csv(path)
    df = df.dropna(axis=1, how="all")
    df["date"] = pd.to_datetime(df["date"], format="ISO8601", utc=True).dt.tz_localize(None)
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    return df
```

- [ ] **Step 5: Run test to verify it passes**

Run: `uv run pytest tests/test_data.py -v`
Expected: PASS (2 passed)

- [ ] **Step 6: Commit**

```bash
git add src/stockpred/data.py tests/conftest.py tests/test_data.py
git commit -m "feat: add data loading and cleaning"
```

---

## Task 4: Feature engineering — indicators + ratios

**Files:**
- Create: `src/stockpred/features.py`
- Test: `tests/test_features.py`

- [ ] **Step 1: Write the failing test**

`tests/test_features.py`:
```python
import numpy as np
import pandas as pd
from stockpred.data import load_data
from stockpred.features import build_features, FEATURE_COLUMNS


def test_build_features_produces_expected_columns(sample_csv):
    df = load_data(sample_csv)
    feats, cols = build_features(df)
    assert cols == FEATURE_COLUMNS
    for c in FEATURE_COLUMNS:
        assert c in feats.columns
    # after dropna there must be usable rows
    assert len(feats.dropna(subset=FEATURE_COLUMNS)) > 0


def test_build_features_is_deterministic(sample_csv):
    df = load_data(sample_csv)
    a, _ = build_features(df)
    b, _ = build_features(df)
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_no_future_leakage(sample_csv):
    """Mutating a future row must not change current-row features."""
    df = load_data(sample_csv)
    base, _ = build_features(df)
    idx = 100  # a row with full lookback
    sym = base.iloc[idx]["symbol"]
    sym_rows = base[base["symbol"] == sym].reset_index()
    target_pos = sym_rows.iloc[60]["index"]
    future_pos = sym_rows.iloc[-1]["index"]

    df2 = df.copy()
    df2.loc[future_pos, ["open", "high", "low", "close", "adj_close"]] *= 1.5
    mutated, _ = build_features(df2)

    row_before = base.loc[target_pos, FEATURE_COLUMNS]
    row_after = mutated.loc[target_pos, FEATURE_COLUMNS]
    pd.testing.assert_series_equal(row_before, row_after, check_names=False)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_features.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'stockpred.features'`

- [ ] **Step 3: Write the indicators + ratios implementation**

`src/stockpred/features.py`:
```python
import numpy as np
import pandas as pd

PRICE_RATIO_COLS = ["sma_20", "sma_50", "ema_12", "ema_26", "bb_upper", "bb_mid", "bb_lower"]

BASE_FEATURES = [
    "return", "log_return", "volume_change", "volatility_20", "rsi_14",
    "stoch_k", "stoch_d", "macd", "macd_signal", "macd_hist", "atr_14", "obv",
    "sma_20_ratio", "sma_50_ratio", "ema_12_ratio", "ema_26_ratio",
    "bb_upper_ratio", "bb_mid_ratio", "bb_lower_ratio",
]

LAG_BASE = ["rsi_14", "volatility_20", "return", "macd_hist"]
N_LAGS = 3
LAG_FEATURES = [f"{f}_lag_{i}" for f in LAG_BASE for i in range(1, N_LAGS + 1)]

ADVANCED_FEATURES = ["rsi_velocity", "macd_velocity", "dist_sma_20", "dist_bb_upper", "trend_strength"]

FEATURE_COLUMNS = BASE_FEATURES + LAG_FEATURES + ADVANCED_FEATURES


def _add_indicators(group: pd.DataFrame) -> pd.DataFrame:
    group["return"] = group["adj_close"].pct_change()
    group["log_return"] = np.log(group["adj_close"] / group["adj_close"].shift(1))
    group["volume_change"] = group["volume"].pct_change()
    group["volatility_20"] = group["log_return"].rolling(window=20).std()
    group["sma_20"] = group["adj_close"].rolling(window=20).mean()
    group["sma_50"] = group["adj_close"].rolling(window=50).mean()
    group["ema_12"] = group["adj_close"].ewm(span=12, adjust=False).mean()
    group["ema_26"] = group["adj_close"].ewm(span=26, adjust=False).mean()
    delta = group["adj_close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    group["rsi_14"] = 100 - (100 / (1 + rs))
    group["macd"] = group["ema_12"] - group["ema_26"]
    group["macd_signal"] = group["macd"].ewm(span=9, adjust=False).mean()
    group["macd_hist"] = group["macd"] - group["macd_signal"]
    std = group["adj_close"].rolling(window=20).std()
    group["bb_mid"] = group["sma_20"]
    group["bb_upper"] = group["bb_mid"] + (std * 2)
    group["bb_lower"] = group["bb_mid"] - (std * 2)
    group["atr_14"] = (group["high"] - group["low"]).rolling(window=14).mean()
    low_min = group["low"].rolling(window=14).min()
    high_max = group["high"].rolling(window=14).max()
    group["stoch_k"] = 100 * (group["adj_close"] - low_min) / (high_max - low_min)
    group["stoch_d"] = group["stoch_k"].rolling(window=3).mean()
    group["obv"] = (np.sign(group["adj_close"].diff()) * group["volume"]).fillna(0).cumsum()
    return group


def _add_ratios(df: pd.DataFrame) -> pd.DataFrame:
    for col in PRICE_RATIO_COLS:
        df[f"{col}_ratio"] = df[col] / df["adj_close"]
    return df


def _add_lags(df: pd.DataFrame) -> pd.DataFrame:
    for feat in LAG_BASE:
        for i in range(1, N_LAGS + 1):
            df[f"{feat}_lag_{i}"] = df.groupby("symbol")[feat].shift(i)
    return df


def _add_advanced(group: pd.DataFrame) -> pd.DataFrame:
    group["rsi_velocity"] = group["rsi_14"].diff(3)
    group["macd_velocity"] = group["macd_hist"].diff(3)
    group["dist_sma_20"] = (group["adj_close"] - group["sma_20"]) / group["sma_20"]
    group["dist_bb_upper"] = (group["bb_upper"] - group["adj_close"]) / group["adj_close"]
    group["trend_strength"] = (group["adj_close"] > group["sma_20"]).rolling(5).sum()
    return group


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Raw OHLCV (sorted by symbol, date) -> feature frame. Pure; no scaling, no NaN drop."""
    df = df.sort_values(["symbol", "date"]).copy()
    df = df.groupby("symbol", group_keys=False).apply(_add_indicators, include_groups=True)
    df = _add_ratios(df)
    df = _add_lags(df)
    df = df.groupby("symbol", group_keys=False).apply(_add_advanced, include_groups=True)
    df = df.replace([np.inf, -np.inf], np.nan)
    return df, FEATURE_COLUMNS
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_features.py -v`
Expected: PASS (3 passed). If `test_no_future_leakage` fails, the cause is a non-backward-looking operation — investigate before proceeding.

- [ ] **Step 5: Commit**

```bash
git add src/stockpred/features.py tests/test_features.py
git commit -m "feat: add feature engineering pipeline (indicators, ratios, lags, advanced)"
```

---

## Task 5: Targets + train/test split helpers

**Files:**
- Modify: `src/stockpred/features.py` (append target + split helpers)
- Test: `tests/test_features.py` (append)

- [ ] **Step 1: Write the failing test (append to `tests/test_features.py`)**

```python
def test_add_targets_creates_horizon_columns(sample_csv):
    df = load_data(sample_csv)
    feats, _ = build_features(df)
    from stockpred.features import add_targets, TARGET_COLUMNS
    out = add_targets(feats, horizons=[1, 3, 5, 7])
    for c in TARGET_COLUMNS:
        assert c in out.columns
    # targets are binary {0,1} where defined
    vals = out["target_1d"].dropna().unique()
    assert set(vals).issubset({0.0, 1.0})


def test_split_by_cutoff(sample_csv):
    df = load_data(sample_csv)
    feats, _ = build_features(df)
    from stockpred.features import add_targets, split_by_cutoff
    out = add_targets(feats, horizons=[1, 3, 5, 7])
    train, test = split_by_cutoff(out, "2019-06-01")
    assert (train["date"] < pd.Timestamp("2019-06-01")).all()
    assert (test["date"] >= pd.Timestamp("2019-06-01")).all()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_features.py -k "targets or cutoff" -v`
Expected: FAIL with `ImportError: cannot import name 'add_targets'`

- [ ] **Step 3: Append implementation to `src/stockpred/features.py`**

```python
TARGET_HORIZONS = [1, 3, 5, 7]
TARGET_COLUMNS = [f"target_{h}d" for h in TARGET_HORIZONS]


def add_targets(df: pd.DataFrame, horizons: list[int] = TARGET_HORIZONS) -> pd.DataFrame:
    df = df.copy()
    for h in horizons:
        future = df.groupby("symbol")["adj_close"].shift(-h)
        df[f"target_{h}d"] = (future > df["adj_close"]).astype(float)
    return df


def split_by_cutoff(df: pd.DataFrame, cutoff: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    ts = pd.Timestamp(cutoff)
    train = df[df["date"] < ts].copy()
    test = df[df["date"] >= ts].copy()
    return train, test
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_features.py -v`
Expected: PASS (all feature tests)

- [ ] **Step 5: Commit**

```bash
git add src/stockpred/features.py tests/test_features.py
git commit -m "feat: add multi-horizon targets and cutoff split"
```

---

## Task 6: Ensemble model (the fix)

**Files:**
- Create: `src/stockpred/model.py`
- Test: `tests/test_model.py`

- [ ] **Step 1: Write the failing test**

`tests/test_model.py`:
```python
import numpy as np
from stockpred.data import load_data
from stockpred.features import build_features, add_targets, split_by_cutoff, FEATURE_COLUMNS
from stockpred.model import StockEnsembleModel


def _prepared(sample_csv):
    df = load_data(sample_csv)
    feats, cols = build_features(df)
    feats = add_targets(feats)
    feats = feats.dropna(subset=cols + ["target_1d"])
    return feats, cols


def test_fit_then_predict_proba_in_unit_range(sample_csv):
    feats, cols = _prepared(sample_csv)
    train, test = split_by_cutoff(feats, "2017-09-01")
    model = StockEnsembleModel(feature_cols=cols, threshold=0.575, random_state=42)
    model.fit(train, target="target_1d")
    proba = model.predict_proba(test)
    assert proba.shape[0] == len(test)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_predict_signal_is_binary(sample_csv):
    feats, cols = _prepared(sample_csv)
    train, test = split_by_cutoff(feats, "2017-09-01")
    model = StockEnsembleModel(feature_cols=cols, random_state=42).fit(train, "target_1d")
    sig = model.predict_signal(test)
    assert set(np.unique(sig)).issubset({0, 1})


def test_predict_from_raw_bars_returns_latest_signal(sample_csv):
    feats, cols = _prepared(sample_csv)
    train, _ = split_by_cutoff(feats, "2017-09-01")
    model = StockEnsembleModel(feature_cols=cols, random_state=42).fit(train, "target_1d")

    raw = load_data(sample_csv)
    one_symbol = raw[raw["symbol"] == "AAA"].tail(80)
    result = model.predict_from_raw_bars(one_symbol)
    assert result["signal"] in (0, 1)
    assert 0.0 <= result["ensemble_prob"] <= 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_model.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'stockpred.model'`

- [ ] **Step 3: Write the implementation**

`src/stockpred/model.py`:
```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .features import build_features


class StockEnsembleModel:
    """Self-contained: scaler + RF + GBM + XGB + threshold. Raw bars -> signal."""

    def __init__(self, feature_cols: list[str], threshold: float = 0.575, random_state: int = 42):
        self.feature_cols = list(feature_cols)
        self.threshold = threshold
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.models: dict = {}

    def fit(self, train_df: pd.DataFrame, target: str) -> "StockEnsembleModel":
        x = self.scaler.fit_transform(train_df[self.feature_cols])
        y = train_df[target].values
        self.models = {
            "rf": RandomForestClassifier(
                n_estimators=100, min_samples_split=50,
                random_state=self.random_state, n_jobs=-1),
            "gbm": GradientBoostingClassifier(
                n_estimators=200, learning_rate=0.05, max_depth=3,
                random_state=self.random_state),
            "xgb": XGBClassifier(
                n_estimators=300, learning_rate=0.02, max_depth=7,
                subsample=0.9, colsample_bytree=0.7, gamma=1,
                random_state=self.random_state, eval_metric="logloss"),
        }
        for m in self.models.values():
            m.fit(x, y)
        return self

    def predict_proba(self, features_df: pd.DataFrame) -> np.ndarray:
        x = self.scaler.transform(features_df[self.feature_cols])
        probs = [m.predict_proba(x)[:, 1] for m in self.models.values()]
        return np.mean(probs, axis=0)

    def predict_signal(self, features_df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(features_df) >= self.threshold).astype(int)

    def predict_from_raw_bars(self, raw_bars: pd.DataFrame) -> dict:
        """raw_bars: OHLCV for ONE symbol, >=60 rows. Returns signal for the latest bar."""
        feats, _ = build_features(raw_bars)
        feats = feats.dropna(subset=self.feature_cols)
        if feats.empty:
            raise ValueError("Not enough history to compute features (need >=60 bars).")
        latest = feats.iloc[[-1]]
        prob = float(self.predict_proba(latest)[0])
        return {
            "symbol": str(latest["symbol"].iloc[0]),
            "signal": int(prob >= self.threshold),
            "ensemble_prob": prob,
        }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_model.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add src/stockpred/model.py tests/test_model.py
git commit -m "feat: add StockEnsembleModel (RF+GBM+XGB) with raw-bars inference"
```

---

## Task 7: Training orchestration + persistence

**Files:**
- Create: `src/stockpred/train.py`
- Test: `tests/test_train.py`

- [ ] **Step 1: Write the failing test**

`tests/test_train.py`:
```python
import joblib
from stockpred.config import Config
from stockpred.train import run_training
from stockpred.model import StockEnsembleModel


def test_run_training_saves_model_and_returns_metrics(sample_csv, tmp_path):
    cfg = Config(
        data_path=str(sample_csv), cutoff="2017-09-01",
        horizons=[1, 3, 5, 7], target_horizon=1,
        threshold=0.575, random_state=42,
    )
    model_dir = tmp_path / "models"
    metrics = run_training(cfg, model_dir=model_dir)

    assert "accuracy" in metrics and "precision" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0
    saved = model_dir / "ensemble.joblib"
    assert saved.exists()
    loaded = joblib.load(saved)
    assert isinstance(loaded, StockEnsembleModel)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_train.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'stockpred.train'`

- [ ] **Step 3: Write the implementation**

`src/stockpred/train.py`:
```python
from pathlib import Path
import joblib
from sklearn.metrics import accuracy_score, precision_score

from .config import Config
from .data import load_data
from .features import build_features, add_targets, split_by_cutoff
from .model import StockEnsembleModel


def run_training(cfg: Config, model_dir: str | Path) -> dict:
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

    # accuracy = directional correctness over ALL test rows (0.5 vote split)
    acc = accuracy_score(y_true, (proba >= 0.5).astype(int))
    # precision = of the rows we SIGNAL buy, fraction that actually went up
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

    joblib.dump(model, model_dir / "ensemble.joblib")
    return metrics
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_train.py -v`
Expected: PASS (1 passed). May take ~10–30s (GBM fit).

- [ ] **Step 5: Commit**

```bash
git add src/stockpred/train.py tests/test_train.py
git commit -m "feat: add training orchestration with model persistence"
```

---

## Task 8: Prediction loader + CLI

**Files:**
- Create: `src/stockpred/predict.py`
- Create: `src/stockpred/__main__.py`
- Test: `tests/test_predict.py`

- [ ] **Step 1: Write the failing test**

`tests/test_predict.py`:
```python
from stockpred.config import Config
from stockpred.train import run_training
from stockpred.predict import load_model, score_symbol
from stockpred.data import load_data


def test_load_and_score(sample_csv, tmp_path):
    cfg = Config(
        data_path=str(sample_csv), cutoff="2017-09-01",
        horizons=[1, 3, 5, 7], target_horizon=1,
        threshold=0.575, random_state=42,
    )
    model_dir = tmp_path / "models"
    run_training(cfg, model_dir=model_dir)

    model = load_model(model_dir)
    raw = load_data(sample_csv)
    bars = raw[raw["symbol"] == "BBB"].tail(80)
    result = score_symbol(model, bars)
    assert result["symbol"] == "BBB"
    assert result["signal"] in (0, 1)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_predict.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'stockpred.predict'`

- [ ] **Step 3: Write the implementation**

`src/stockpred/predict.py`:
```python
from pathlib import Path
import joblib
import pandas as pd

from .model import StockEnsembleModel


def load_model(model_dir: str | Path) -> StockEnsembleModel:
    path = Path(model_dir) / "ensemble.joblib"
    if not path.exists():
        raise FileNotFoundError(f"No trained model at {path}. Run training first.")
    return joblib.load(path)


def score_symbol(model: StockEnsembleModel, raw_bars: pd.DataFrame) -> dict:
    return model.predict_from_raw_bars(raw_bars)
```

- [ ] **Step 4: Write the CLI**

`src/stockpred/__main__.py`:
```python
import argparse
from pathlib import Path

from .config import load_config
from .data import load_data
from .train import run_training
from .predict import load_model, score_symbol


def main() -> None:
    parser = argparse.ArgumentParser(prog="stockpred")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train and persist the ensemble")
    p_train.add_argument("--config", default="config.yaml")

    p_pred = sub.add_parser("predict", help="Score the latest bars for one symbol")
    p_pred.add_argument("--config", default="config.yaml")
    p_pred.add_argument("--symbol", required=True)

    args = parser.parse_args()
    cfg = load_config(args.config)
    model_dir = Path(getattr(cfg, "data_path", ".")).parent.parent / "models"
    # model_dir resolves to ./models when config uses model_dir; prefer explicit:
    import yaml
    with open(args.config) as f:
        model_dir = Path(yaml.safe_load(f).get("model_dir", "models"))

    if args.command == "train":
        metrics = run_training(cfg, model_dir=model_dir)
        print("--- Training complete ---")
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
    elif args.command == "predict":
        model = load_model(model_dir)
        df = load_data(cfg.data_path)
        bars = df[df["symbol"] == args.symbol].tail(80)
        if bars.empty:
            raise SystemExit(f"No data for symbol {args.symbol}")
        result = score_symbol(model, bars)
        print(result)


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run test to verify it passes**

Run: `uv run pytest tests/test_predict.py -v`
Expected: PASS (1 passed)

- [ ] **Step 6: Commit**

```bash
git add src/stockpred/predict.py src/stockpred/__main__.py tests/test_predict.py
git commit -m "feat: add prediction loader and CLI (train/predict)"
```

---

## Task 9: End-to-end baseline run (exit gate)

**Files:**
- Create: `README.md`

- [ ] **Step 1: Run the full test suite**

Run: `uv run pytest -v`
Expected: ALL tests pass.

- [ ] **Step 2: Train on the real data**

Run: `uv run python -m stockpred train --config config.yaml`
Expected: prints `accuracy`, `precision`, `trade_count`, `test_rows`. Accuracy should land roughly 0.50–0.57 (near coin-flip — this is expected, see spec §0). `models/ensemble.joblib` is created.

- [ ] **Step 3: Score one symbol**

Run: `uv run python -m stockpred predict --config config.yaml --symbol ABAT`
Expected: prints a dict like `{'symbol': 'ABAT', 'signal': 0, 'ensemble_prob': 0.5x}`.

- [ ] **Step 4: Write `README.md`**

```markdown
# StockPredictor

Stock price-direction predictor — production pipeline (Phase 1: refactor).

## Setup
```bash
uv sync --extra dev
```

## Train
```bash
uv run python -m stockpred train --config config.yaml
```

## Predict (latest signal for one symbol)
```bash
uv run python -m stockpred predict --config config.yaml --symbol ABAT
```

## Test
```bash
uv run pytest
```

> Note: near coin-flip accuracy is expected for daily direction prediction. This is a
> learning/paper-trading pipeline, not a trading recommendation. See
> `docs/superpowers/specs/2026-06-23-stockpredictor-production-mlflow-azure-design.md`.

Next: Phase 2 wraps this in MLflow tracking + a pyfunc model.
```

- [ ] **Step 5: Commit**

```bash
git add README.md
git commit -m "docs: add README and confirm Phase 1 baseline run"
```

---

## Self-Review Notes

- **Spec coverage (Phase 1 only):** repo structure (§4.1) → Tasks 1–8; feature pipeline shared train/serve (§4.2) → Task 4 + `predict_from_raw_bars`; ensemble fix + persisted scaler (§3.1, §3.3) → Task 6 (`StockEnsembleModel` owns the `StandardScaler`, saved via joblib in Task 7); mislabeled metric fix (§3.4) → Task 7 reports accuracy and precision separately with correct definitions; raw-bars→signal contract (§4.4) → Task 6/8. MLflow (§5), Azure (§6 P3/P4) deliberately deferred.
- **Placeholder scan:** none — every code/test step has full content.
- **Type consistency:** `build_features → (df, FEATURE_COLUMNS)`, `add_targets`, `split_by_cutoff`, `StockEnsembleModel(feature_cols, threshold, random_state)` with `.fit/.predict_proba/.predict_signal/.predict_from_raw_bars`, `run_training(cfg, model_dir)→dict`, `load_model/score_symbol` — names consistent across Tasks 4–8.
- **Known follow-up for Phase 2:** the GBM hyperparameters here are reasonable defaults (the notebook never actually built GBM); revisit during MLflow experiment tracking.
