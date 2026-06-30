import shutil
from pathlib import Path
import pandas as pd

from .data import load_data


def export_sample_bars(df: pd.DataFrame, n_per_symbol: int = 100) -> pd.DataFrame:
    """Keep the last N bars per symbol — enough lookback for the feature pipeline."""
    return df.groupby("symbol", group_keys=False).tail(n_per_symbol)


def build_space_assets(out_dir, model_path, data_path: str,
                       package_dir: str = "src/stockpred",
                       n_per_symbol: int = 100) -> Path:
    """Assemble the Hugging Face Space folder: the model, a copy of the stockpred
    package, and a trimmed sample-bars CSV."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    shutil.copy(model_path, out / "ensemble.joblib")

    pkg_dst = out / "stockpred"
    if pkg_dst.exists():
        shutil.rmtree(pkg_dst)
    shutil.copytree(package_dir, pkg_dst, ignore=shutil.ignore_patterns("__pycache__"))

    df = load_data(data_path)
    sample = export_sample_bars(df, n_per_symbol=n_per_symbol)
    sample.to_csv(out / "sample_bars.csv", index=False)
    return out
