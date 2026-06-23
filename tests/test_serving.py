import types
import joblib
from stockpred.data import load_data
from stockpred.features import build_features, add_targets, split_by_cutoff
from stockpred.model import StockEnsembleModel
from stockpred.serving import StockEnsemblePyfunc


def _fit_and_dump(sample_csv, tmp_path):
    df = load_data(sample_csv)
    feats, cols = build_features(df)
    feats = add_targets(feats)
    feats = feats.dropna(subset=cols + ["target_1d"])
    train, _ = split_by_cutoff(feats, "2017-09-01")
    model = StockEnsembleModel(feature_cols=cols, random_state=42).fit(train, "target_1d")
    path = tmp_path / "ensemble.joblib"
    joblib.dump(model, path)
    return path


def test_pyfunc_load_context_and_predict(sample_csv, tmp_path):
    path = _fit_and_dump(sample_csv, tmp_path)
    pyf = StockEnsemblePyfunc()
    # mimic the MLflow context object: an attribute `artifacts` dict
    ctx = types.SimpleNamespace(artifacts={"ensemble": str(path)})
    pyf.load_context(ctx)

    raw = load_data(sample_csv)
    bars = raw[raw["symbol"] == "BBB"].tail(80)
    out = pyf.predict(None, bars)
    assert list(out.columns) == ["symbol", "signal", "ensemble_prob"]
    assert out.iloc[0]["symbol"] == "BBB"
    assert out.iloc[0]["signal"] in (0, 1)


def test_pyfunc_accepts_string_dates(sample_csv, tmp_path):
    path = _fit_and_dump(sample_csv, tmp_path)
    pyf = StockEnsemblePyfunc()
    pyf.load_context(types.SimpleNamespace(artifacts={"ensemble": str(path)}))

    raw = load_data(sample_csv)
    bars = raw[raw["symbol"] == "AAA"].tail(80).copy()
    bars["date"] = bars["date"].astype(str)  # JSON-style string dates from an HTTP request
    out = pyf.predict(None, bars)
    assert out.iloc[0]["signal"] in (0, 1)
