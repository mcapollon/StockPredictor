import shutil
from pathlib import Path


def build_space_assets(out_dir, model_path, package_dir: str = "src/stockpred") -> Path:
    """Assemble the Hugging Face Space folder: the trained model plus a copy of the
    stockpred package. Live market data is fetched at runtime, so no sample CSV is bundled."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    shutil.copy(model_path, out / "ensemble.joblib")

    pkg_dst = out / "stockpred"
    if pkg_dst.exists():
        shutil.rmtree(pkg_dst)
    shutil.copytree(package_dir, pkg_dst, ignore=shutil.ignore_patterns("__pycache__"))

    return out
