import numpy as np
import pandas as pd
from stockpred.data import load_data
from stockpred.features import build_features, FEATURE_COLUMNS


def test_build_features_produces_expected_columns(sample_csv):
    df = load_data(sample_csv)
    feats, cols = build_features(df)
    assert cols == FEATURE_COLUMNS
    for c in FEATURE_COLUMNS:
        assert c in feats.columns
    # after dropna there must be usable rows
    assert len(feats.dropna(subset=FEATURE_COLUMNS)) > 0


def test_build_features_is_deterministic(sample_csv):
    df = load_data(sample_csv)
    a, _ = build_features(df)
    b, _ = build_features(df)
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_no_future_leakage(sample_csv):
    """Mutating a future row must not change current-row features."""
    df = load_data(sample_csv)
    base, _ = build_features(df)
    idx = 100  # a row with full lookback
    sym = base.iloc[idx]["symbol"]
    sym_rows = base[base["symbol"] == sym].reset_index()
    target_pos = sym_rows.iloc[60]["index"]
    future_pos = sym_rows.iloc[-1]["index"]

    df2 = df.copy()
    df2.loc[future_pos, ["open", "high", "low", "close", "adj_close"]] *= 1.5
    mutated, _ = build_features(df2)

    row_before = base.loc[target_pos, FEATURE_COLUMNS]
    row_after = mutated.loc[target_pos, FEATURE_COLUMNS]
    pd.testing.assert_series_equal(row_before, row_after, check_names=False)
