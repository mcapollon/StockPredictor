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
