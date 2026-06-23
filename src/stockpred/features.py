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


def _apply_per_symbol(df: pd.DataFrame, func) -> pd.DataFrame:
    """Apply `func` to each symbol's group, keeping the symbol column. Version-robust
    (avoids GroupBy.apply include_groups behaviour that changed across pandas versions)."""
    parts = [func(g.copy()) for _, g in df.groupby("symbol", sort=False)]
    return pd.concat(parts)


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Raw OHLCV (sorted by symbol, date) -> feature frame. Pure; no scaling, no NaN drop."""
    df = df.sort_values(["symbol", "date"]).copy()
    df = _apply_per_symbol(df, _add_indicators)
    df = _add_ratios(df)
    df = _add_lags(df)
    df = _apply_per_symbol(df, _add_advanced)
    df = df.replace([np.inf, -np.inf], np.nan)
    return df, FEATURE_COLUMNS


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
