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
