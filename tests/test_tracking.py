import mlflow
from stockpred.config import Config
from stockpred.data import load_data
from stockpred.tracking import track_training


def test_track_training_logs_registers_and_reloads(sample_csv, tmp_path):
    cfg = Config(
        data_path=str(sample_csv), cutoff="2017-09-01",
        horizons=[1, 3, 5, 7], target_horizon=1,
        threshold=0.575, random_state=42,
    )
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    out = track_training(
        cfg, model_dir=tmp_path / "models",
        tracking_uri=uri, experiment="test-exp",
        run_name="t1", register_as="test-ensemble",
    )
    assert out["run_id"]
    assert out["model_uri"].endswith("/model")

    # the logged run recorded params + metrics
    mlflow.set_tracking_uri(uri)
    run = mlflow.get_run(out["run_id"])
    assert run.data.params["threshold"] == "0.575"
    assert "accuracy" in run.data.metrics

    # the model reloads and scores a raw-bars window
    loaded = mlflow.pyfunc.load_model(out["model_uri"])
    raw = load_data(sample_csv)
    bars = raw[raw["symbol"] == "AAA"].tail(80)
    pred = loaded.predict(bars)
    assert "signal" in pred.columns

    # the model was registered
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    versions = client.search_model_versions("name='test-ensemble'")
    assert len(versions) >= 1
