from matplotlib.figure import Figure
from stockpred.data import load_data
from stockpred.report import build_verdict, build_price_chart


def _bars(sample_csv):
    df = load_data(sample_csv)
    return df[df["symbol"] == "AAA"].tail(120).reset_index(drop=True)


def test_build_verdict_buy_case(sample_csv):
    bars = _bars(sample_csv)
    result = {"symbol": "AAA", "signal": 1, "ensemble_prob": 0.62}
    text = build_verdict(bars, result, threshold=0.575)
    assert "AAA" in text
    assert "$" in text
    assert "UP" in text
    assert "62.0%" in text
    assert "BUY" in text
    assert "Conviction" in text


def test_build_verdict_no_trade_case(sample_csv):
    bars = _bars(sample_csv)
    result = {"symbol": "AAA", "signal": 0, "ensemble_prob": 0.482}
    text = build_verdict(bars, result, threshold=0.575)
    assert "DOWN" in text
    assert "48.2%" in text
    assert "No trade" in text
    assert "coin-flip" in text  # LOW conviction wording


def test_build_price_chart_has_three_lines(sample_csv):
    bars = _bars(sample_csv)
    fig = build_price_chart(bars)
    assert isinstance(fig, Figure)
    assert len(fig.axes[0].lines) == 3  # close + SMA-20 + SMA-50
