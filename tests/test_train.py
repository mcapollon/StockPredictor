import joblib
import pandas as pd
from stockpred.config import Config
from stockpred.train import run_training, TrainingResult
from stockpred.model import StockEnsembleModel


def test_run_training_returns_result_and_saves_model(sample_csv, tmp_path):
    cfg = Config(
        data_path=str(sample_csv), cutoff="2017-09-01",
        horizons=[1, 3, 5, 7], target_horizon=1,
        threshold=0.575, random_state=42,
    )
    model_dir = tmp_path / "models"
    result = run_training(cfg, model_dir=model_dir)

    assert isinstance(result, TrainingResult)
    assert "accuracy" in result.metrics and "precision" in result.metrics
    assert 0.0 <= result.metrics["accuracy"] <= 1.0
    assert isinstance(result.model, StockEnsembleModel)
    assert result.feature_cols == result.model.feature_cols
    # input_example is a raw OHLCV window for one symbol, enough for features
    assert {"symbol", "date", "open", "high", "low", "close", "adj_close", "volume"} <= set(result.input_example.columns)
    assert len(result.input_example) >= 60
    assert result.input_example["symbol"].nunique() == 1

    saved = model_dir / "ensemble.joblib"
    assert saved.exists()
    loaded = joblib.load(saved)
    assert isinstance(loaded, StockEnsembleModel)
