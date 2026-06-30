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
