# StockPredictor — Richer Result UX Design

**Date:** 2026-06-30
**Status:** Approved design (pending spec review)
**Phase:** 5 (improves the deployed live Gradio Space)

## 1. Goal

The current app returns a single bare line (`A: ⚪ NO SIGNAL — ensemble prob 0.482`) that means
nothing to a user. Replace it with a **plain-language verdict** plus a **price chart**, so the
result is interpretable at a glance — without overstating the model's near-coin-flip confidence.

## 2. Locked decisions

| Decision | Choice |
|----------|--------|
| Result content | Plain-language verdict **+** a 6-month price chart with SMA-20/50 |
| Charting | matplotlib (already a dependency), headless `Agg` backend, shown via `gr.Plot` |
| Presentation code | New pure module `src/stockpred/report.py` (no Gradio, no network) |
| Display price basis | `close` (what users recognize); model still decides on adjusted features internally |
| Honesty | Verdict states direction lean, % chance up, signal vs threshold, and a conviction bucket |

## 3. Architecture

### 3.1 New module: `src/stockpred/report.py`

Pure presentation helpers. The only module importing matplotlib; sets the `Agg` backend at
import so it runs headless on the Space.

`build_verdict(bars: pd.DataFrame, result: dict, threshold: float) -> str`:
- `result` is the `predict_from_raw_bars` output `{symbol, signal, ensemble_prob}`.
- Composes a multi-line string:
  - `SYMBOL — $<last close> (as of <last date>)`
  - Direction lean: `UP` if `ensemble_prob > 0.5` else `DOWN`, with `<pct>% chance up`.
  - Signal line: if `signal == 1` → `BUY signal (>= <threshold> bar)`; else
    `No trade — below the <threshold> buy bar`.
  - Conviction bucket from `abs(ensemble_prob - 0.5)`: `>=0.10` HIGH, `>=0.05` MODERATE,
    else `LOW (~coin-flip)`.
  - Recent context: `~1-month move: <pct>%` from the close ~21 bars ago to the latest close
    (uses the available window if fewer than 21 bars).

`build_price_chart(bars: pd.DataFrame) -> matplotlib.figure.Figure`:
- Plots the last ~126 bars of `close` plus `SMA-20` and `SMA-50` (rolling means of `close`),
  x-axis = date, titled with the symbol. Returns the `Figure` (not shown/saved here).

### 3.2 App changes: `deploy/app.py`

- `predict_ticker(ticker)` returns a **tuple** `(verdict_str, figure_or_none)`:
  - success → `(build_verdict(...), build_price_chart(bars))`
  - fetch error (`ValueError`/other) → `(message, None)` (no chart on error).
- UI adds a `gr.Plot` below the verdict textbox; the ticker submit/button wires to both outputs.

## 4. Data flow

```
ticker -> fetch_bars -> bars
       -> model.predict_from_raw_bars(bars) -> result
       -> build_verdict(bars, result, model.threshold)   # text
       -> build_price_chart(bars)                          # figure
       -> (verdict, figure) shown in the UI
```

## 5. Error handling

- Fetch failure: `predict_ticker` returns `(friendly message, None)`; the plot area clears.
- `build_verdict` / `build_price_chart` assume valid bars (guaranteed by `fetch_bars`, which
  already enforces >=60 rows). No extra guarding needed for the happy path.

## 6. Testing strategy (all offline)

- **`build_verdict`:** feed sample bars + a canned `result` dict (both a buy and a no-trade case)
  + a threshold. Assert the string contains the symbol, a price, `UP`/`DOWN`, the percentage,
  `BUY`/`No trade`, and a conviction word.
- **`build_price_chart`:** feed sample bars → assert it returns a `matplotlib.figure.Figure`
  whose axis has 3 lines (price + 2 SMAs).
- **App:** `predict_ticker` returns `(str, Figure)` on success (injected fetcher returning sample
  bars) and `(str, None)` on fetch error. No network, no browser.

## 7. Out of scope (YAGNI)

- Probability gauge widget, indicator tables, candlestick charts, company fundamentals.
- Caching, historical backtests in the UI, multi-symbol comparison.
- Any change to the model or the signal logic — this is presentation only.

## 8. Risks / notes

- **Display price (`close`) vs model basis (`adj_close`):** for recent data they are effectively
  equal (no dividends/splits in the window), so the chart matches what the model sees. Noted so a
  future reader doesn't "fix" a non-bug.
- **matplotlib `Agg` backend** must be set before `pyplot` use, or a headless server errors. The
  module sets it at import.
- A friendlier UI must not look more confident than the model is — the conviction bucket and the
  "~coin-flip" wording keep the honesty banner's spirit in the result itself.
