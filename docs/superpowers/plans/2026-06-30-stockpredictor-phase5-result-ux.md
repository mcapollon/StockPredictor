# StockPredictor Phase 5 — Richer Result UX Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the app's bare one-line result with a plain-language verdict plus a 6-month price chart, so a user can interpret the prediction at a glance.

**Architecture:** A new pure module `src/stockpred/report.py` provides `build_verdict` (text) and `build_price_chart` (matplotlib Figure) — no Gradio, no network, so both are unit-tested offline. `deploy/app.py` wires them: `predict_ticker` returns `(verdict, figure)` and the UI gains a `gr.Plot`.

**Tech Stack:** existing stack + matplotlib (already installed), `gr.Plot`.

**Scope:** Implements spec `docs/superpowers/specs/2026-06-30-stockpredictor-result-ux-design.md`. Exit gate: offline suite passes; running the app locally for a real ticker shows a verdict + chart.

---

## File Structure

| File | Change | Responsibility |
|------|--------|----------------|
| `src/stockpred/report.py` | Create | `build_verdict` (text) + `build_price_chart` (Figure); only matplotlib user (Agg) |
| `deploy/app.py` | Modify | `predict_ticker -> (verdict, figure)`; UI adds `gr.Plot` |
| `tests/test_report.py` | Create | verdict content (buy + no-trade) + chart returns a 3-line Figure |
| `tests/test_app.py` | Modify | `predict_ticker` returns `(str, Figure)` / `(str, None)` |

---

## Task 1: Presentation helpers (`report.py`)

**Files:**
- Create: `src/stockpred/report.py`
- Test: `tests/test_report.py`

- [ ] **Step 1: Write the failing test `tests/test_report.py`**

```python
from matplotlib.figure import Figure
from stockpred.data import load_data
from stockpred.report import build_verdict, build_price_chart


def _bars(sample_csv):
    df = load_data(sample_csv)
    return df[df["symbol"] == "AAA"].tail(120).reset_index(drop=True)


def test_build_verdict_buy_case(sample_csv):
    bars = _bars(sample_csv)
    result = {"symbol": "AAA", "signal": 1, "ensemble_prob": 0.62}
    text = build_verdict(bars, result, threshold=0.575)
    assert "AAA" in text
    assert "$" in text
    assert "UP" in text
    assert "62.0%" in text
    assert "BUY" in text
    assert "Conviction" in text


def test_build_verdict_no_trade_case(sample_csv):
    bars = _bars(sample_csv)
    result = {"symbol": "AAA", "signal": 0, "ensemble_prob": 0.482}
    text = build_verdict(bars, result, threshold=0.575)
    assert "DOWN" in text
    assert "48.2%" in text
    assert "No trade" in text
    assert "coin-flip" in text  # LOW conviction wording


def test_build_price_chart_has_three_lines(sample_csv):
    bars = _bars(sample_csv)
    fig = build_price_chart(bars)
    assert isinstance(fig, Figure)
    assert len(fig.axes[0].lines) == 3  # close + SMA-20 + SMA-50
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_report.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'stockpred.report'`.

- [ ] **Step 3: Implement `src/stockpred/report.py`**

```python
import matplotlib
matplotlib.use("Agg")  # headless backend — must be set before pyplot use
import matplotlib.pyplot as plt
import pandas as pd


def _pct(now: float, then: float) -> float:
    return (now / then - 1.0) * 100.0


def build_verdict(bars: pd.DataFrame, result: dict, threshold: float) -> str:
    bars = bars.sort_values("date").reset_index(drop=True)
    last = bars.iloc[-1]
    price = float(last["close"])
    date = pd.to_datetime(last["date"]).date()
    prob = float(result["ensemble_prob"])
    lean = "UP" if prob > 0.5 else "DOWN"

    if result["signal"] == 1:
        signal_line = f"BUY signal (>= {threshold:.1%} buy bar)"
    else:
        signal_line = f"No trade — below the {threshold:.1%} buy bar"

    edge = abs(prob - 0.5)
    if edge >= 0.10:
        conviction = "HIGH"
    elif edge >= 0.05:
        conviction = "MODERATE"
    else:
        conviction = "LOW (~coin-flip)"

    lookback = min(21, len(bars) - 1)
    month_move = _pct(price, float(bars.iloc[-1 - lookback]["close"])) if lookback > 0 else 0.0

    return (
        f"{result['symbol']} — ${price:,.2f} (as of {date})\n"
        f"Leans {lean} — {prob * 100:.1f}% chance up next day\n"
        f"{signal_line}\n"
        f"Conviction: {conviction}\n"
        f"~1-month move: {month_move:+.1f}%"
    )


def build_price_chart(bars: pd.DataFrame) -> "plt.Figure":
    bars = bars.sort_values("date").reset_index(drop=True)
    dates = pd.to_datetime(bars["date"])
    close = bars["close"].astype(float)
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    symbol = str(bars["symbol"].iloc[-1])

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(dates, close, label="Close", linewidth=1.5)
    ax.plot(dates, sma20, label="SMA-20", linewidth=1.0)
    ax.plot(dates, sma50, label="SMA-50", linewidth=1.0)
    ax.set_title(f"{symbol} — last {len(bars)} trading days")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_report.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add src/stockpred/report.py tests/test_report.py
git commit -m "feat: add verdict + price-chart presentation helpers"
```

---

## Task 2: Wire verdict + chart into the app

**Files:**
- Modify: `deploy/app.py`
- Modify: `tests/test_app.py`

- [ ] **Step 1: Rewrite the test `tests/test_app.py`**

```python
import importlib.util
from pathlib import Path

import joblib
from matplotlib.figure import Figure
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


def test_predict_ticker_returns_verdict_and_figure(sample_csv, tmp_path):
    model, df = _train_model(sample_csv, tmp_path)
    bars = df[df["symbol"] == "AAA"].tail(120)

    app = _load_app_module()
    predict = app.make_predict_fn(model, fetch_fn=lambda t: bars)
    verdict, fig = predict("AAA")
    assert isinstance(verdict, str)
    assert "chance up" in verdict
    assert isinstance(fig, Figure)


def test_predict_ticker_error_returns_message_and_no_figure(sample_csv, tmp_path):
    model, _ = _train_model(sample_csv, tmp_path)

    def bad_fetch(ticker):
        raise ValueError("Couldn't find data for 'ZZZ' — check the symbol.")

    app = _load_app_module()
    predict = app.make_predict_fn(model, fetch_fn=bad_fetch)
    verdict, fig = predict("ZZZ")
    assert "check the symbol" in verdict
    assert fig is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_app.py -v`
Expected: FAIL — `predict_ticker` currently returns a single string, not a `(str, Figure)` tuple (unpacking error / `fig` undefined).

- [ ] **Step 3: Update `deploy/app.py`**

Replace the whole file with:

```python
import os
import joblib
import gradio as gr

from stockpred.livedata import fetch_bars
from stockpred.report import build_verdict, build_price_chart

ASSET_DIR = os.path.dirname(os.path.abspath(__file__))


def load_model(model_path):
    return joblib.load(model_path)


def make_predict_fn(model, fetch_fn):
    def predict_ticker(ticker):
        try:
            bars = fetch_fn(ticker)
        except ValueError as e:
            return str(e), None
        except Exception:
            return "Data fetch failed — try again in a moment.", None
        res = model.predict_from_raw_bars(bars)
        verdict = build_verdict(bars, res, model.threshold)
        fig = build_price_chart(bars)
        return verdict, fig
    return predict_ticker


def build_demo(predict_fn):
    with gr.Blocks(title="Stock Direction Predictor") as demo:
        gr.Markdown(
            "# 📈 Stock Direction Predictor\n"
            "Type a ticker (e.g. `AAPL`) for a next-day direction signal from an RF+GBM+XGB ensemble.\n\n"
            "**Not financial advice.** Daily direction is ~coin-flip; this is an experimental learning demo."
        )
        ticker = gr.Textbox(label="Ticker symbol", placeholder="AAPL")
        verdict = gr.Textbox(label="Verdict", lines=5)
        chart = gr.Plot(label="Price — last 6 months")
        ticker.submit(predict_fn, inputs=ticker, outputs=[verdict, chart])
        gr.Button("Predict").click(predict_fn, inputs=ticker, outputs=[verdict, chart])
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
git commit -m "feat: app shows verdict + price chart"
```

---

## Task 3: Build, verify, deploy note (exit gate)

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Full offline test suite**

Run: `uv run pytest -q`
Expected: ALL pass.

- [ ] **Step 2: Rebuild Space assets**

Run:
```bash
uv run python -m stockpred export-space --out deploy
```
Expected: `deploy/stockpred/` now includes `report.py`; `deploy/ensemble.joblib` present.

- [ ] **Step 3: Headless verify the new result (real fetch)**

Run:
```bash
uv run python -c "
import joblib
from stockpred.livedata import fetch_bars
from stockpred.report import build_verdict, build_price_chart
m = joblib.load('deploy/ensemble.joblib')
bars = fetch_bars('AAPL', '6mo')
res = m.predict_from_raw_bars(bars)
print(build_verdict(bars, res, m.threshold))
fig = build_price_chart(bars)
print('figure lines:', len(fig.axes[0].lines))
"
```
Expected: prints the multi-line verdict (symbol, price, lean, signal, conviction, 1-month move)
and `figure lines: 3`. (Optional visual check: `uv run python deploy/app.py` → http://127.0.0.1:7860.)

- [ ] **Step 4: Update `README.md`** — under the deploy section's local-run note, change the app
  comment line to describe the richer output. Replace the line:

```
uv run python deploy/app.py                                   # http://127.0.0.1:7860 — type e.g. AAPL
```
with:
```
uv run python deploy/app.py                                   # http://127.0.0.1:7860 — verdict + price chart
```

And under Roadmap, add:
```markdown
- **Phase 5 (done):** richer result — plain-language verdict + 6-month price chart.
```

- [ ] **Step 5: Commit**

```bash
git add README.md
git commit -m "docs: document richer result UX"
```

- [ ] **Step 6: Redeploy to Hugging Face** (user step — needs the token)

```bash
uv run python -c "from huggingface_hub import upload_folder; upload_folder(folder_path='deploy', repo_id='mcapollon/stock-direction-predictor', repo_type='space', ignore_patterns=['__pycache__','*.pyc'])"
```

---

## Self-Review Notes

- **Spec coverage:** `build_verdict` (price/date, lean, % up, signal-vs-threshold, conviction, 1-month move) → Task 1 (§3.1); `build_price_chart` (close + SMA-20/50, Figure) → Task 1 (§3.1); `predict_ticker -> (verdict, figure)` + `gr.Plot` → Task 2 (§3.2); error → `(message, None)` → Task 2 (§5); offline tests + headless verify → Tasks 1–3 (§6). matplotlib `Agg` set at import (§8) → Task 1 Step 3.
- **Placeholder scan:** none — full code in every step.
- **Type consistency:** `build_verdict(bars, result, threshold) -> str` and `build_price_chart(bars) -> Figure` (Task 1) consumed exactly in `predict_ticker` (Task 2) using `model.threshold` (a real `StockEnsembleModel` attribute from Phase 1) and `predict_from_raw_bars`'s `{symbol, signal, ensemble_prob}` dict. App returns a 2-tuple everywhere; UI `outputs=[verdict, chart]` matches.
- **Display vs model basis:** chart/verdict use `close`; model uses adjusted features internally — equal for the recent window (spec §8). Not a bug.
