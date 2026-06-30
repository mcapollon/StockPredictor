import importlib.util
from pathlib import Path

import joblib
from stockpred.data import load_data
from stockpred.features import build_features, add_targets, split_by_cutoff
from stockpred.model import StockEnsembleModel
from stockpred.spaceutils import export_sample_bars


def _load_app_module():
    path = Path("deploy/app.py").resolve()
    spec = importlib.util.spec_from_file_location("space_app", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_predict_symbol_returns_signal_string(sample_csv, tmp_path):
    # build a real model + sample bars
    df = load_data(sample_csv)
    feats, cols = build_features(df)
    feats = add_targets(feats)
    feats = feats.dropna(subset=cols + ["target_1d"])
    train, _ = split_by_cutoff(feats, "2017-09-01")
    model = StockEnsembleModel(feature_cols=cols, random_state=42).fit(train, "target_1d")
    model_path = tmp_path / "ensemble.joblib"
    joblib.dump(model, model_path)
    sample_path = tmp_path / "sample_bars.csv"
    export_sample_bars(df, 100).to_csv(sample_path, index=False)

    app = _load_app_module()
    mdl, sample = app.load_assets(model_path, sample_path)
    predict = app.make_predict_fn(mdl, sample)

    msg = predict("AAA")
    assert isinstance(msg, str)
    assert ("BUY" in msg) or ("NO SIGNAL" in msg)
    assert "prob" in msg
