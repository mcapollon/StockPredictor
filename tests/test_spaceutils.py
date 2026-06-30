from stockpred.spaceutils import build_space_assets


def test_build_space_assets_copies_model_and_package(tmp_path):
    model_path = tmp_path / "ensemble.joblib"
    model_path.write_bytes(b"PLACEHOLDER")

    out = tmp_path / "deploy"
    build_space_assets(out, model_path=model_path, package_dir="src/stockpred")

    assert (out / "ensemble.joblib").exists()
    assert (out / "stockpred" / "model.py").exists()
    assert (out / "stockpred" / "livedata.py").exists()
    # no bundled sample data anymore
    assert not (out / "sample_bars.csv").exists()
