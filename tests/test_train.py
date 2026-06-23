import joblib
from stockpred.config import Config
from stockpred.train import run_training
from stockpred.model import StockEnsembleModel


def test_run_training_saves_model_and_returns_metrics(sample_csv, tmp_path):
    cfg = Config(
        data_path=str(sample_csv), cutoff="2017-09-01",
        horizons=[1, 3, 5, 7], target_horizon=1,
        threshold=0.575, random_state=42,
    )
    model_dir = tmp_path / "models"
    metrics = run_training(cfg, model_dir=model_dir)

    assert "accuracy" in metrics and "precision" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0
    saved = model_dir / "ensemble.joblib"
    assert saved.exists()
    loaded = joblib.load(saved)
    assert isinstance(loaded, StockEnsembleModel)
