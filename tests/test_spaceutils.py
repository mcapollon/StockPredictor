from stockpred.data import load_data
from stockpred.spaceutils import export_sample_bars, build_space_assets


def test_export_sample_bars_keeps_last_n_per_symbol(sample_csv):
    df = load_data(sample_csv)
    out = export_sample_bars(df, n_per_symbol=100)
    counts = out.groupby("symbol").size()
    assert (counts == 100).all()
    assert set(out["symbol"].unique()) == set(df["symbol"].unique())


def test_build_space_assets_creates_folder(sample_csv, tmp_path):
    # a stand-in model file (build copies, does not load it)
    model_path = tmp_path / "ensemble.joblib"
    model_path.write_bytes(b"PLACEHOLDER")

    out = tmp_path / "deploy"
    package_dir = "src/stockpred"
    build_space_assets(out, model_path=model_path, data_path=str(sample_csv),
                       package_dir=package_dir)

    assert (out / "ensemble.joblib").exists()
    assert (out / "stockpred" / "model.py").exists()
    assert (out / "stockpred" / "features.py").exists()
    assert (out / "sample_bars.csv").exists()
    # sample csv has the trimmed bars
    import pandas as pd
    s = pd.read_csv(out / "sample_bars.csv")
    assert {"symbol", "date", "adj_close"} <= set(s.columns)
