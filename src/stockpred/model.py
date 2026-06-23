import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .features import build_features


class StockEnsembleModel:
    """Self-contained: scaler + RF + GBM + XGB + threshold. Raw bars -> signal."""

    def __init__(self, feature_cols: list[str], threshold: float = 0.575, random_state: int = 42):
        self.feature_cols = list(feature_cols)
        self.threshold = threshold
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.models: dict = {}

    def fit(self, train_df: pd.DataFrame, target: str) -> "StockEnsembleModel":
        x = self.scaler.fit_transform(train_df[self.feature_cols])
        y = train_df[target].values
        self.models = {
            "rf": RandomForestClassifier(
                n_estimators=100, min_samples_split=50,
                random_state=self.random_state, n_jobs=-1),
            "gbm": GradientBoostingClassifier(
                n_estimators=200, learning_rate=0.05, max_depth=3,
                random_state=self.random_state),
            "xgb": XGBClassifier(
                n_estimators=300, learning_rate=0.02, max_depth=7,
                subsample=0.9, colsample_bytree=0.7, gamma=1,
                random_state=self.random_state, eval_metric="logloss"),
        }
        for m in self.models.values():
            m.fit(x, y)
        return self

    def predict_proba(self, features_df: pd.DataFrame) -> np.ndarray:
        x = self.scaler.transform(features_df[self.feature_cols])
        probs = [m.predict_proba(x)[:, 1] for m in self.models.values()]
        return np.mean(probs, axis=0)

    def predict_signal(self, features_df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(features_df) >= self.threshold).astype(int)

    def predict_from_raw_bars(self, raw_bars: pd.DataFrame) -> dict:
        """raw_bars: OHLCV for ONE symbol, >=60 rows. Returns signal for the latest bar."""
        feats, _ = build_features(raw_bars)
        feats = feats.dropna(subset=self.feature_cols)
        if feats.empty:
            raise ValueError("Not enough history to compute features (need >=60 bars).")
        latest = feats.iloc[[-1]]
        prob = float(self.predict_proba(latest)[0])
        return {
            "symbol": str(latest["symbol"].iloc[0]),
            "signal": int(prob >= self.threshold),
            "ensemble_prob": prob,
        }
