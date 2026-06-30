# StockPredictor Phase 4 — Live Any-Symbol Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the deployed Gradio Space accept ANY typed ticker — fetch ~6 months of daily bars live via yfinance, run the model, return a signal. Remove the bundled `sample_bars.csv` and the fixed-symbol dropdown.

**Architecture:** A new `livedata.py` adapter isolates yfinance and normalizes its output to the raw OHLCV schema. The Gradio app takes a text ticker and a **dependency-injected** fetcher (`make_predict_fn(model, fetch_fn)`) so the predict logic is unit-tested offline while the one network-touching function is mocked separately. `spaceutils` stops bundling sample data.

**Tech Stack:** Phase 1–3 stack + `yfinance`. Serving model unchanged (joblib `StockEnsembleModel`).

**Scope:** Implements spec `docs/superpowers/specs/2026-06-30-stockpredictor-live-symbol-design.md`. Exit gate: offline suite passes; a manual live fetch (real ticker) returns a signal; the Space rebuilds without `sample_bars.csv`.

---

## File Structure

| File | Change | Responsibility |
|------|--------|----------------|
| `pyproject.toml` | Modify | Add `yfinance` to the `deploy` extra |
| `src/stockpred/livedata.py` | Create | `fetch_bars(ticker, period)` — yfinance → raw OHLCV schema (only networked module) |
| `deploy/app.py` | Modify | Text-ticker UI; `make_predict_fn(model, fetch_fn)`; live fetch + friendly errors |
| `src/stockpred/spaceutils.py` | Modify | Drop `export_sample_bars` + csv; `build_space_assets(out, model, package)` |
| `src/stockpred/__main__.py` | Modify | `export-space` no longer passes `data_path` |
| `deploy/requirements.txt` | Modify | Add `yfinance` |
| `.gitignore` | Modify | Drop the `deploy/sample_bars.csv` line |
| `tests/test_livedata.py` | Create | fetch_bars mapping/fallback/errors (yfinance mocked) |
| `tests/test_app.py` | Modify | Inject fake fetcher; signal string + friendly-error |
| `tests/test_spaceutils.py` | Modify | New `build_space_assets` contract (no csv) |
| `README.md` | Modify | Live-symbol usage |

---

## Task 1: Add yfinance dependency

**Files:**
- Modify: `pyproject.toml`

- [ ] **Step 1: Add `yfinance` to the `deploy` extra**

```toml
[project.optional-dependencies]
dev = ["pytest>=8.0"]
deploy = ["gradio>=4.0", "huggingface_hub>=0.24", "yfinance>=0.2.40"]
```

- [ ] **Step 2: Install + verify**

Run: `uv sync --extra dev --extra deploy`
Then: `uv run python -c "import yfinance; print('yfinance', yfinance.__version__)"`
Expected: prints a yfinance version.

- [ ] **Step 3: Commit**

```bash
git add pyproject.toml uv.lock
git commit -m "chore: add yfinance dependency"
```

---

## Task 2: Live data adapter (`livedata.py`)

**Files:**
- Create: `src/stockpred/livedata.py`
- Test: `tests/test_livedata.py`

- [ ] **Step 1: Write the failing test `tests/test_livedata.py`**

```python
import numpy as np
import pandas as pd
import pytest
import stockpred.livedata as livedata


def _yahoo_frame(n=120, multiindex=False, with_adj=True, ticker="AAPL"):
    idx = pd.date_range("2025-01-01", periods=n, freq="B", name="Date")
    cols = {
        "Open": np.linspace(100, 110, n),
        "High": np.linspace(101, 111, n),
        "Low": np.linspace(99, 109, n),
        "Close": np.linspace(100, 110, n),
        "Adj Close": np.linspace(100, 110, n),
        "Volume": np.linspace(1e6, 2e6, n),
    }
    if not with_adj:
        cols.pop("Adj Close")
    df = pd.DataFrame(cols, index=idx)
    if multiindex:
        df.columns = pd.MultiIndex.from_product([df.columns, [ticker]])
    return df


def test_fetch_bars_maps_to_raw_schema(monkeypatch):
    monkeypatch.setattr(livedata.yf, "download", lambda *a, **k: _yahoo_frame(120))
    out = livedata.fetch_bars("aapl")
    assert list(out.columns) == ["symbol", "date", "open", "high", "low", "close", "adj_close", "volume"]
    assert (out["symbol"] == "AAPL").all()
    assert pd.api.types.is_datetime64_any_dtype(out["date"])
    assert len(out) == 120


def test_fetch_bars_flattens_multiindex(monkeypatch):
    monkeypatch.setattr(livedata.yf, "download", lambda *a, **k: _yahoo_frame(120, multiindex=True))
    out = livedata.fetch_bars("AAPL")
    assert "adj_close" in out.columns
    assert len(out) == 120


def test_fetch_bars_adj_close_fallback(monkeypatch):
    monkeypatch.setattr(livedata.yf, "download", lambda *a, **k: _yahoo_frame(120, with_adj=False))
    out = livedata.fetch_bars("AAPL")
    assert (out["adj_close"] == out["close"]).all()


def test_fetch_bars_empty_raises(monkeypatch):
    monkeypatch.setattr(livedata.yf, "download", lambda *a, **k: pd.DataFrame())
    with pytest.raises(ValueError, match="find data"):
        livedata.fetch_bars("NOPE")


def test_fetch_bars_too_short_raises(monkeypatch):
    monkeypatch.setattr(livedata.yf, "download", lambda *a, **k: _yahoo_frame(30))
    with pytest.raises(ValueError, match="Not enough history"):
        livedata.fetch_bars("AAPL")


def test_fetch_bars_blank_raises():
    with pytest.raises(ValueError, match="enter a ticker"):
        livedata.fetch_bars("   ")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_livedata.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'stockpred.livedata'`.

- [ ] **Step 3: Implement `src/stockpred/livedata.py`**

```python
import pandas as pd
import yfinance as yf


def fetch_bars(ticker: str, period: str = "6mo") -> pd.DataFrame:
    """Fetch recent daily OHLCV for one ticker and normalize to the raw schema:
    symbol, date, open, high, low, close, adj_close, volume.

    Raises ValueError (with a user-facing message) on blank/unknown ticker or
    insufficient history. This is the only module that touches the network.
    """
    ticker = (ticker or "").strip().upper()
    if not ticker:
        raise ValueError("Please enter a ticker symbol.")

    raw = yf.download(ticker, period=period, auto_adjust=False, progress=False)
    if raw is None or len(raw) == 0:
        raise ValueError(f"Couldn't find data for '{ticker}' — check the symbol.")

    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()  # 'Date' becomes a column

    if "Adj Close" not in df.columns:
        df["Adj Close"] = df["Close"]

    dates = pd.to_datetime(df["Date"])
    if getattr(dates.dt, "tz", None) is not None:
        dates = dates.dt.tz_localize(None)

    out = pd.DataFrame({
        "symbol": ticker,
        "date": dates.values,
        "open": df["Open"].values,
        "high": df["High"].values,
        "low": df["Low"].values,
        "close": df["Close"].values,
        "adj_close": df["Adj Close"].values,
        "volume": df["Volume"].values,
    })
    out = out.dropna(subset=["adj_close"]).reset_index(drop=True)

    if len(out) < 60:
        raise ValueError(f"Not enough history for '{ticker}' to compute indicators.")
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_livedata.py -v`
Expected: PASS (6 passed).

- [ ] **Step 5: Commit**

```bash
git add src/stockpred/livedata.py tests/test_livedata.py
git commit -m "feat: add yfinance live-data adapter (fetch_bars)"
```

---

## Task 3: Refactor the Gradio app for live tickers

**Files:**
- Modify: `deploy/app.py`
- Modify: `tests/test_app.py`

- [ ] **Step 1: Rewrite the test `tests/test_app.py`**

```python
import importlib.util
from pathlib import Path

import joblib
from stockpred.data import load_data
from stockpred.features import build_features, add_targets, split_by_cutoff
from stockpred.model import StockEnsembleModel


def _load_app_module():
    path = Path("deploy/app.py").resolve()
    spec = importlib.util.spec_from_file_location("space_app", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _train_model(sample_csv, tmp_path):
    df = load_data(sample_csv)
    feats, cols = build_features(df)
    feats = add_targets(feats)
    feats = feats.dropna(subset=cols + ["target_1d"])
    train, _ = split_by_cutoff(feats, "2017-09-01")
    model = StockEnsembleModel(feature_cols=cols, random_state=42).fit(train, "target_1d")
    path = tmp_path / "ensemble.joblib"
    joblib.dump(model, path)
    return model, df


def test_predict_ticker_returns_signal(sample_csv, tmp_path):
    model, df = _train_model(sample_csv, tmp_path)
    bars = df[df["symbol"] == "AAA"].tail(100)

    app = _load_app_module()
    predict = app.make_predict_fn(model, fetch_fn=lambda t: bars)
    msg = predict("AAA")
    assert ("BUY" in msg) or ("NO SIGNAL" in msg)
    assert "prob" in msg


def test_predict_ticker_handles_fetch_error(sample_csv, tmp_path):
    model, _ = _train_model(sample_csv, tmp_path)

    def bad_fetch(ticker):
        raise ValueError("Couldn't find data for 'ZZZ' — check the symbol.")

    app = _load_app_module()
    predict = app.make_predict_fn(model, fetch_fn=bad_fetch)
    msg = predict("ZZZ")
    assert "check the symbol" in msg
    assert "BUY" not in msg
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_app.py -v`
Expected: FAIL (`make_predict_fn` now expects a `fetch_fn`; old signature/`load_assets` gone).

- [ ] **Step 3: Rewrite `deploy/app.py`**

```python
import os
import joblib
import gradio as gr

from stockpred.livedata import fetch_bars

ASSET_DIR = os.path.dirname(os.path.abspath(__file__))


def load_model(model_path):
    return joblib.load(model_path)


def make_predict_fn(model, fetch_fn):
    def predict_ticker(ticker):
        try:
            bars = fetch_fn(ticker)
        except ValueError as e:
            return str(e)
        except Exception:
            return "Data fetch failed — try again in a moment."
        res = model.predict_from_raw_bars(bars)
        label = "🟢 BUY" if res["signal"] == 1 else "⚪ NO SIGNAL"
        return f"{res['symbol']}: {label}  —  ensemble prob {res['ensemble_prob']:.3f}"
    return predict_ticker


def build_demo(predict_fn):
    with gr.Blocks(title="Stock Direction Predictor") as demo:
        gr.Markdown(
            "# 📈 Stock Direction Predictor\n"
            "Type a ticker (e.g. `AAPL`) for a next-day direction signal from an RF+GBM+XGB ensemble.\n\n"
            "**Not financial advice.** Daily direction is ~coin-flip; this is an experimental learning demo."
        )
        ticker = gr.Textbox(label="Ticker symbol", placeholder="AAPL")
        out = gr.Textbox(label="Next-day signal")
        ticker.submit(predict_fn, inputs=ticker, outputs=out)
        gr.Button("Predict").click(predict_fn, inputs=ticker, outputs=out)
    return demo


if __name__ == "__main__":
    model = load_model(os.path.join(ASSET_DIR, "ensemble.joblib"))
    predict_fn = make_predict_fn(model, fetch_bars)
    build_demo(predict_fn).launch(server_name="0.0.0.0", server_port=7860)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_app.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add deploy/app.py tests/test_app.py
git commit -m "feat: live ticker input in Gradio app (injected fetcher)"
```

---

## Task 4: Drop bundled sample data from the Space builder

**Files:**
- Modify: `src/stockpred/spaceutils.py`
- Modify: `src/stockpred/__main__.py`
- Modify: `tests/test_spaceutils.py`

- [ ] **Step 1: Rewrite the test `tests/test_spaceutils.py`**

```python
from stockpred.spaceutils import build_space_assets


def test_build_space_assets_copies_model_and_package(tmp_path):
    model_path = tmp_path / "ensemble.joblib"
    model_path.write_bytes(b"PLACEHOLDER")

    out = tmp_path / "deploy"
    build_space_assets(out, model_path=model_path, package_dir="src/stockpred")

    assert (out / "ensemble.joblib").exists()
    assert (out / "stockpred" / "model.py").exists()
    assert (out / "stockpred" / "livedata.py").exists()
    # no bundled sample data anymore
    assert not (out / "sample_bars.csv").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_spaceutils.py -v`
Expected: FAIL (`build_space_assets` still requires `data_path`; `export_sample_bars` import in other code).

- [ ] **Step 3: Simplify `src/stockpred/spaceutils.py`**

Replace the whole file with:

```python
import shutil
from pathlib import Path


def build_space_assets(out_dir, model_path, package_dir: str = "src/stockpred") -> Path:
    """Assemble the Hugging Face Space folder: the trained model plus a copy of the
    stockpred package. Live market data is fetched at runtime, so no sample CSV is bundled."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    shutil.copy(model_path, out / "ensemble.joblib")

    pkg_dst = out / "stockpred"
    if pkg_dst.exists():
        shutil.rmtree(pkg_dst)
    shutil.copytree(package_dir, pkg_dst, ignore=shutil.ignore_patterns("__pycache__"))

    return out
```

- [ ] **Step 4: Update the `export-space` branch in `src/stockpred/__main__.py`**

Replace the `export-space` command branch with (drops `data_path`):

```python
    elif args.command == "export-space":
        from .spaceutils import build_space_assets
        out = build_space_assets(
            args.out,
            model_path=model_dir / "ensemble.joblib",
            package_dir=args.package_dir,
        )
        print(f"Space assets written to {out}/ (ensemble.joblib, stockpred/)")
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_spaceutils.py tests/test_cli.py -v`
Expected: PASS (the spaceutils contract + both CLI help tests).

- [ ] **Step 6: Commit**

```bash
git add src/stockpred/spaceutils.py src/stockpred/__main__.py tests/test_spaceutils.py
git commit -m "refactor: Space no longer bundles sample data (live fetch)"
```

---

## Task 5: Space requirements + gitignore

**Files:**
- Modify: `deploy/requirements.txt`
- Modify: `.gitignore`

- [ ] **Step 1: Add `yfinance` to `deploy/requirements.txt`**

```
gradio>=4.0
pandas>=2.2
numpy>=1.26
scikit-learn>=1.5
xgboost>=2.1
joblib>=1.4
yfinance>=0.2.40
```

- [ ] **Step 2: Remove the stale sample-csv ignore line from `.gitignore`**

Delete the line:
```
deploy/sample_bars.csv
```
(Leave `deploy/stockpred/` and `deploy/ensemble.joblib` ignored.)

- [ ] **Step 3: Verify the app still imports cleanly**

Run: `uv run python -c "import importlib.util, pathlib; s=importlib.util.spec_from_file_location('a', pathlib.Path('deploy/app.py').resolve()); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); print('ok', hasattr(m, 'make_predict_fn'))"`
Expected: prints `ok True`.

- [ ] **Step 4: Commit**

```bash
git add deploy/requirements.txt .gitignore
git commit -m "chore: add yfinance to Space requirements; drop stale ignore"
```

---

## Task 6: Build, live smoke, deploy (exit gate)

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Full offline test suite**

Run: `uv run pytest -q`
Expected: ALL pass (no network used — yfinance is mocked in tests).

- [ ] **Step 2: Rebuild the Space assets (no csv now)**

Run:
```bash
uv run python -m stockpred train --config config.yaml    # if models/ensemble.joblib absent
uv run python -m stockpred export-space --out deploy
```
Expected: `deploy/` has `ensemble.joblib` + `stockpred/` and NO `sample_bars.csv`. Delete a stale one if present: `rm -f deploy/sample_bars.csv`.

- [ ] **Step 3: Manual live smoke (real network)**

Run:
```bash
uv run python -c "
from stockpred.livedata import fetch_bars
from deploy_app_helper import *  # noqa
" 2>/dev/null || uv run python -c "
import joblib
from stockpred.livedata import fetch_bars
m = joblib.load('deploy/ensemble.joblib')
bars = fetch_bars('AAPL', '6mo')
print('fetched', len(bars), 'bars')
print(m.predict_from_raw_bars(bars))
"
```
Expected: prints the bar count (~120) and a `{symbol, signal, ensemble_prob}` dict for AAPL.
(If Yahoo rate-limits, retry; this step depends on a live external service.)

- [ ] **Step 4: Update `README.md`**

In the "Deploy: Hugging Face Space" section, replace the local-run lines with:

```markdown
Build the Space assets (trained model + package copy), then run the live app locally:

```bash
uv run python -m stockpred train --config config.yaml      # if not already trained
uv run python -m stockpred export-space --out deploy
uv run python deploy/app.py     # http://127.0.0.1:7860  — type any ticker (e.g. AAPL)
```
```

And under Roadmap, add:
```markdown
- **Phase 4 (done):** live any-symbol predictions — type any ticker, fetched via yfinance.
```

- [ ] **Step 5: Commit**

```bash
git add README.md
git commit -m "docs: document live any-symbol app"
```

- [ ] **Step 6: Redeploy to Hugging Face** (user step — needs the token)

Re-run the upload from the README (`huggingface-cli login` then `create_repo`/`upload_folder` with
`ignore_patterns=['__pycache__','*.pyc']`). The Space now installs `yfinance` and serves live.

---

## Self-Review Notes

- **Spec coverage:** yfinance adapter + schema normalize + multiindex/adj-close/empty/short handling (§3.1) → Task 2; text-input app + injected fetcher + friendly errors (§3.2, §5) → Task 3; drop sample csv + `build_space_assets` change (§3.3) → Task 4; `yfinance` in Space reqs (§3.3) → Task 5; offline-mock tests + manual live smoke (§6) → Tasks 2,3,6. Out-of-scope items (§7) not implemented by design.
- **Placeholder scan:** none. Step 3 of Task 6 has a `|| ` fallback one-liner so it runs even without a helper module — both branches are complete commands.
- **Type consistency:** `fetch_bars(ticker, period="6mo") -> DataFrame` (Task 2) injected as `fetch_fn` into `make_predict_fn(model, fetch_fn)` (Task 3); `build_space_assets(out_dir, model_path, package_dir)` (Task 4) matches the CLI call and test. `predict_from_raw_bars` returns `{symbol, signal, ensemble_prob}` (Phase 1), consumed in `predict_ticker`. Removed `export_sample_bars`/`load_assets`/`sample_bars.csv` consistently across app, spaceutils, tests, gitignore.
- **Network isolation:** only `fetch_bars` imports yfinance; all automated tests mock it; the single real-network step is manual (Task 6 Step 3).
