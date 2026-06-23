from pathlib import Path
import pandas as pd


def load_data(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find data file: {path}")
    df = pd.read_csv(path)
    df = df.dropna(axis=1, how="all")
    df["date"] = pd.to_datetime(df["date"], format="ISO8601", utc=True).dt.tz_localize(None)
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    return df
