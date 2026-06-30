from stockpred.spaceutils import build_space_assets, SPACE_REQUIREMENTS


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


def test_build_space_assets_generates_requirements(tmp_path):
    model_path = tmp_path / "ensemble.joblib"
    model_path.write_bytes(b"PLACEHOLDER")

    out = tmp_path / "deploy"
    build_space_assets(out, model_path=model_path, package_dir="src/stockpred")

    reqs = (out / "requirements.txt").read_text()
    # matplotlib + yfinance must be present (report.py / livedata.py need them at runtime)
    assert "matplotlib" in reqs
    assert "yfinance" in reqs
    assert "gradio" in reqs
    # single source of truth: the file is exactly SPACE_REQUIREMENTS
    assert reqs.strip().splitlines() == list(SPACE_REQUIREMENTS)
