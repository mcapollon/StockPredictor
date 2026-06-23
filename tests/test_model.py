import numpy as np
from stockpred.data import load_data
from stockpred.features import build_features, add_targets, split_by_cutoff, FEATURE_COLUMNS
from stockpred.model import StockEnsembleModel


def _prepared(sample_csv):
    df = load_data(sample_csv)
    feats, cols = build_features(df)
    feats = add_targets(feats)
    feats = feats.dropna(subset=cols + ["target_1d"])
    return feats, cols


def test_fit_then_predict_proba_in_unit_range(sample_csv):
    feats, cols = _prepared(sample_csv)
    train, test = split_by_cutoff(feats, "2017-09-01")
    model = StockEnsembleModel(feature_cols=cols, threshold=0.575, random_state=42)
    model.fit(train, target="target_1d")
    proba = model.predict_proba(test)
    assert proba.shape[0] == len(test)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_predict_signal_is_binary(sample_csv):
    feats, cols = _prepared(sample_csv)
    train, test = split_by_cutoff(feats, "2017-09-01")
    model = StockEnsembleModel(feature_cols=cols, random_state=42).fit(train, "target_1d")
    sig = model.predict_signal(test)
    assert set(np.unique(sig)).issubset({0, 1})


def test_predict_from_raw_bars_returns_latest_signal(sample_csv):
    feats, cols = _prepared(sample_csv)
    train, _ = split_by_cutoff(feats, "2017-09-01")
    model = StockEnsembleModel(feature_cols=cols, random_state=42).fit(train, "target_1d")

    raw = load_data(sample_csv)
    one_symbol = raw[raw["symbol"] == "AAA"].tail(80)
    result = model.predict_from_raw_bars(one_symbol)
    assert result["signal"] in (0, 1)
    assert 0.0 <= result["ensemble_prob"] <= 1.0
