"""Build a training CSV from Yahoo Finance.

The dataset used during development is not committed (large, regenerable), so this
rebuilds an equivalent one in the raw schema the pipeline expects:

    symbol, date, open, high, low, close, adj_close, volume

Usage:
    uv run python scripts/fetch_data.py --out Data/bars.csv
    uv run python scripts/fetch_data.py --out Data/bars.csv --symbols AAPL MSFT NVDA
"""

import argparse
from pathlib import Path

import pandas as pd
import yfinance as yf

# A liquid, sector-spread default basket. Enough rows to train on, small enough
# to download in a minute or two.
DEFAULT_SYMBOLS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AMD",
    "INTC", "CSCO", "ORCL", "IBM", "QCOM", "TXN", "ADBE", "CRM",
    "JPM", "BAC", "WFC", "GS", "V", "MA", "AXP", "BLK",
    "JNJ", "PFE", "MRK", "ABBV", "UNH", "TMO", "LLY", "BMY",
    "XOM", "CVX", "COP", "SLB", "CAT", "DE", "BA", "GE",
    "WMT", "COST", "TGT", "HD", "MCD", "SBUX", "NKE", "PG",
    "KO", "PEP", "T", "VZ", "DIS", "NEE", "DUK", "SO",
]


def fetch_symbol(symbol: str, start: str, end: str | None) -> pd.DataFrame:
    """Download one symbol and normalize it to the raw schema."""
    raw = yf.download(symbol, start=start, end=end, auto_adjust=False, progress=False)
    if raw is None or len(raw) == 0:
        return pd.DataFrame()

    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()

    if "Adj Close" not in df.columns:
        df["Adj Close"] = df["Close"]

    dates = pd.to_datetime(df["Date"])
    if getattr(dates.dt, "tz", None) is not None:
        dates = dates.dt.tz_localize(None)

    out = pd.DataFrame({
        "symbol": symbol,
        "date": dates.values,
        "open": df["Open"].values,
        "high": df["High"].values,
        "low": df["Low"].values,
        "close": df["Close"].values,
        "adj_close": df["Adj Close"].values,
        "volume": df["Volume"].values,
    })
    return out.dropna(subset=["adj_close"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the training CSV from Yahoo Finance")
    parser.add_argument("--out", default="Data/bars.csv", help="Output CSV path")
    parser.add_argument("--symbols", nargs="*", default=DEFAULT_SYMBOLS)
    parser.add_argument("--start", default="2015-01-01", help="First bar date (needs history well before config cutoff)")
    parser.add_argument("--end", default=None, help="Last bar date (default: today)")
    args = parser.parse_args()

    frames = []
    for i, symbol in enumerate(args.symbols, 1):
        df = fetch_symbol(symbol, args.start, args.end)
        status = f"{len(df)} rows" if len(df) else "SKIPPED (no data)"
        print(f"[{i}/{len(args.symbols)}] {symbol}: {status}")
        if len(df):
            frames.append(df)

    if not frames:
        raise SystemExit("No data downloaded — check your network connection or symbol list.")

    combined = pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"])
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path, index=False)
    print(f"\nWrote {len(combined):,} rows / {combined['symbol'].nunique()} symbols -> {out_path}")


if __name__ == "__main__":
    main()
