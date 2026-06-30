import shutil
from pathlib import Path

# Single source of truth for the Hugging Face Space's runtime dependencies.
# This is intentionally a curated SUBSET of the project deps: it covers everything the
# Space actually imports at runtime (app.py -> livedata, report, model, features) and
# deliberately omits heavy/unused ones (mlflow, pyyaml) to keep the image small.
# Add a Space dependency HERE — `export-space` regenerates requirements.txt from it.
SPACE_REQUIREMENTS = [
    "gradio>=4.0",
    "pandas>=2.2",
    "numpy>=1.26",
    "scikit-learn>=1.5",
    "xgboost>=2.1",
    "joblib>=1.4",
    "matplotlib>=3.8",
    "yfinance>=0.2.40",
]


def build_space_assets(out_dir, model_path, package_dir: str = "src/stockpred") -> Path:
    """Assemble the Hugging Face Space folder: the trained model, a copy of the stockpred
    package, and a generated requirements.txt (from SPACE_REQUIREMENTS). Live market data is
    fetched at runtime, so no sample CSV is bundled."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    shutil.copy(model_path, out / "ensemble.joblib")

    pkg_dst = out / "stockpred"
    if pkg_dst.exists():
        shutil.rmtree(pkg_dst)
    shutil.copytree(package_dir, pkg_dst, ignore=shutil.ignore_patterns("__pycache__"))

    (out / "requirements.txt").write_text("\n".join(SPACE_REQUIREMENTS) + "\n")

    return out
