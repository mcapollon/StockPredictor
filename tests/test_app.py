import importlib.util
from pathlib import Path

import joblib
from matplotlib.figure import Figure
from stockpred.data import load_data
from stockpred.features import build_features, add_targets, split_by_cutoff
from stockpred.model import StockEnsembleModel


def _load_app_module():
    path = Path("deploy/app.py").resolve()
    spec = importlib.util.spec_from_file_location("space_app", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _train_model(sample_csv, tmp_path):
    df = load_data(sample_csv)
    feats, cols = build_features(df)
    feats = add_targets(feats)
    feats = feats.dropna(subset=cols + ["target_1d"])
    train, _ = split_by_cutoff(feats, "2017-09-01")
    model = StockEnsembleModel(feature_cols=cols, random_state=42).fit(train, "target_1d")
    path = tmp_path / "ensemble.joblib"
    joblib.dump(model, path)
    return model, df


def test_predict_ticker_returns_verdict_and_figure(sample_csv, tmp_path):
    model, df = _train_model(sample_csv, tmp_path)
    bars = df[df["symbol"] == "AAA"].tail(120)

    app = _load_app_module()
    predict = app.make_predict_fn(model, fetch_fn=lambda t: bars)
    verdict, fig = predict("AAA")
    assert isinstance(verdict, str)
    assert "chance up" in verdict
    assert isinstance(fig, Figure)


def test_predict_ticker_error_returns_message_and_no_figure(sample_csv, tmp_path):
    model, _ = _train_model(sample_csv, tmp_path)

    def bad_fetch(ticker):
        raise ValueError("Couldn't find data for 'ZZZ' — check the symbol.")

    app = _load_app_module()
    predict = app.make_predict_fn(model, fetch_fn=bad_fetch)
    verdict, fig = predict("ZZZ")
    assert "check the symbol" in verdict
    assert fig is None
