from pathlib import Path
import joblib
import pandas as pd

from .model import StockEnsembleModel


def load_model(model_dir: str | Path) -> StockEnsembleModel:
    path = Path(model_dir) / "ensemble.joblib"
    if not path.exists():
        raise FileNotFoundError(f"No trained model at {path}. Run training first.")
    return joblib.load(path)


def score_symbol(model: StockEnsembleModel, raw_bars: pd.DataFrame) -> dict:
    return model.predict_from_raw_bars(raw_bars)
