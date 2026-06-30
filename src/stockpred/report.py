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
