from dataclasses import dataclass
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score

from .config import Config
from .data import load_data
from .features import build_features, add_targets, split_by_cutoff
from .model import StockEnsembleModel


@dataclass
class TrainingResult:
    model: StockEnsembleModel
    metrics: dict
    feature_cols: list[str]
    input_example: pd.DataFrame


def run_training(cfg: Config, model_dir: str | Path) -> TrainingResult:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    target = f"target_{cfg.target_horizon}d"

    df = load_data(cfg.data_path)
    feats, cols = build_features(df)
    feats = add_targets(feats, horizons=cfg.horizons)
    feats = feats.dropna(subset=cols + [target])

    train_df, test_df = split_by_cutoff(feats, cfg.cutoff)

    model = StockEnsembleModel(feature_cols=cols, threshold=cfg.threshold,
                               random_state=cfg.random_state)
    model.fit(train_df, target=target)

    proba = model.predict_proba(test_df)
    signal = (proba >= cfg.threshold).astype(int)
    y_true = test_df[target].values

    acc = accuracy_score(y_true, (proba >= 0.5).astype(int))
    if signal.sum() > 0:
        prec = precision_score(y_true[signal == 1], signal[signal == 1], zero_division=0)
    else:
        prec = 0.0

    metrics = {
        "accuracy": float(acc),
        "precision": float(prec),
        "trade_count": int(signal.sum()),
        "test_rows": int(len(test_df)),
    }

    # A raw-OHLCV window for one symbol, used as the MLflow input example.
    last_symbol = df["symbol"].iloc[-1]
    input_example = df[df["symbol"] == last_symbol].tail(80).reset_index(drop=True)

    joblib.dump(model, model_dir / "ensemble.joblib")
    return TrainingResult(model=model, metrics=metrics, feature_cols=cols,
                          input_example=input_example)
