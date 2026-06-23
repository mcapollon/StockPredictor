import pandas as pd
import pytest
from stockpred.data import load_data


def test_load_data_parses_and_sorts(sample_csv):
    df = load_data(sample_csv)
    assert {"symbol", "date", "adj_close", "volume"} <= set(df.columns)
    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    # tz stripped (naive)
    assert df["date"].dt.tz is None
    # sorted by symbol then date
    sub = df[df["symbol"] == "AAA"]
    assert sub["date"].is_monotonic_increasing


def test_load_data_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "nope.csv")
