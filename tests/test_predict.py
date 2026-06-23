from stockpred.config import Config
from stockpred.train import run_training
from stockpred.predict import load_model, score_symbol
from stockpred.data import load_data


def test_load_and_score(sample_csv, tmp_path):
    cfg = Config(
        data_path=str(sample_csv), cutoff="2017-09-01",
        horizons=[1, 3, 5, 7], target_horizon=1,
        threshold=0.575, random_state=42,
    )
    model_dir = tmp_path / "models"
    run_training(cfg, model_dir=model_dir)

    model = load_model(model_dir)
    raw = load_data(sample_csv)
    bars = raw[raw["symbol"] == "BBB"].tail(80)
    result = score_symbol(model, bars)
    assert result["symbol"] == "BBB"
    assert result["signal"] in (0, 1)
