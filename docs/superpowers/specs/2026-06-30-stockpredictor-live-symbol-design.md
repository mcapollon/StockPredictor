# StockPredictor — Live Any-Symbol Predictions Design

**Date:** 2026-06-30
**Status:** Approved design (pending spec review)
**Phase:** 4 (extends the deployed HF Gradio Space)

## 1. Goal

Turn the deployed Gradio Space from a fixed-dropdown demo into a real app: the user types
**any** ticker, the app fetches recent market data live, runs it through the model, and returns a
next-day direction signal. Remove the bundled `sample_bars.csv` and the fixed 98-symbol list.

## 2. Locked decisions

| Decision | Choice |
|----------|--------|
| Data source | **yfinance** (free, no API key, returns our OHLCV schema) |
| Input | **Pure free-text ticker**, fully live (no dropdown, no bundled sample data) |
| Fetch window | **6 months** of daily bars (~126 trading days; covers the 50-bar feature warmup) |
| Serving model | Unchanged — the lightweight joblib `StockEnsembleModel` (raw bars → signal) |
| Testability | **Inject the fetcher** into the app; mock `yf.download` in `fetch_bars` tests |

## 3. Architecture

### 3.1 New module: `src/stockpred/livedata.py`

A thin adapter isolating the external dependency.

`fetch_bars(ticker: str, period: str = "6mo") -> pd.DataFrame`:

1. Call `yfinance.download(ticker, period=period, auto_adjust=False, progress=False)`.
2. Normalize Yahoo's output to the raw schema the pipeline expects:
   `symbol, date, open, high, low, close, adj_close, volume`.
   - Flatten multi-level columns (yfinance returns a column MultiIndex for a single ticker in
     recent versions) by taking the price-field level.
   - If `Adj Close` is absent, fall back to `Close` for `adj_close`.
   - `date` from the DatetimeIndex (tz-stripped); `symbol` = the uppercased ticker.
3. Raise `ValueError` with a clear message if the result is empty (unknown ticker) or has fewer
   than 60 rows (insufficient history).

This is the **only** module that imports `yfinance` or touches the network.

### 3.2 App refactor: `deploy/app.py`

- `make_predict_fn(model, fetch_fn)` — `fetch_fn(ticker) -> raw bars`. Returns a
  `predict_ticker(ticker)` closure that fetches, scores via `model.predict_from_raw_bars`, and
  formats the signal. Catches `ValueError`/network errors and returns a friendly message string.
- UI: a `gr.Textbox` for the ticker + a Predict button + a result textbox. The honest "not
  financial advice / experimental" banner stays.
- `__main__` wires the real `fetch_bars` as `fetch_fn` and launches on `0.0.0.0:7860`.

### 3.3 Space assets: `src/stockpred/spaceutils.py`

- `build_space_assets` stops writing `sample_bars.csv` (no longer needed). It still copies the
  model and the `stockpred` package into `deploy/`.
- `export_sample_bars` is removed (only consumer was the bundled csv).
- `deploy/requirements.txt` gains `yfinance`.

## 4. Data flow

```
user types "AAPL"
  -> fetch_bars("AAPL", "6mo")          # yfinance -> normalized raw OHLCV (~126 rows)
  -> model.predict_from_raw_bars(bars)  # features (50-bar warmup) -> scale -> ensemble
  -> "🟢 BUY — ensemble prob 0.61"       # signal for the latest bar
```

## 5. Error handling

| Condition | User sees |
|-----------|-----------|
| Empty result (unknown ticker) | "Couldn't find data for 'XYZ' — check the symbol." |
| Network / Yahoo failure | "Data fetch failed — try again in a moment." |
| Fewer than 60 bars | "Not enough history for 'XYZ' to compute indicators." |

No stack traces reach the UI. `fetch_bars` raises `ValueError`; the app catches and formats.

## 6. Testing strategy

- **`fetch_bars` (offline):** monkeypatch `yfinance.download` to return a synthetic Yahoo-shaped
  DataFrame. Assert: schema mapping correct; missing-`Adj Close` falls back to `Close`;
  multi-level columns flattened; empty result raises `ValueError`.
- **App predict logic (offline):** inject a fake `fetch_fn` returning sample bars; assert
  `predict_ticker` returns a BUY / NO-SIGNAL string, and returns a friendly message (not an
  exception) when the fetcher raises.
- **Manual live smoke (exit gate):** run the app against real yfinance for one well-known ticker
  (e.g. AAPL) and confirm a signal comes back. Not part of the automated suite (network/flaky).

## 7. Out of scope (YAGNI)

- Intraday / real-time streaming data (daily bars only).
- Caching or rate-limit handling beyond a friendly error.
- Multiple tickers per request, portfolios, or charts.
- Retraining on live data or expanding the training universe.
- Any real-money trading. The model stays a ~coin-flip learning demo.

## 8. Risks / notes

- **yfinance is unofficial** — Yahoo can change formats or rate-limit. The adapter isolates this;
  if it breaks, only `fetch_bars` needs fixing. Surface failures as the friendly network message.
- **Out-of-universe / out-of-vintage inference:** the model trained on a fixed 98-symbol set with
  data ending mid-2026. Live predictions on arbitrary tickers are statistically reasonable (pooled
  training generalizes across symbols) but experimental. UI banner makes this explicit.
- **Cold start:** first request also pays the yfinance import + network round-trip; acceptable for
  a free demo.
