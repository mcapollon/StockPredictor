import os
import joblib
import gradio as gr

from stockpred.livedata import fetch_bars
from stockpred.report import build_verdict, build_price_chart

ASSET_DIR = os.path.dirname(os.path.abspath(__file__))


def load_model(model_path):
    return joblib.load(model_path)


def make_predict_fn(model, fetch_fn):
    def predict_ticker(ticker):
        try:
            bars = fetch_fn(ticker)
        except ValueError as e:
            return str(e), None
        except Exception:
            return "Data fetch failed — try again in a moment.", None
        res = model.predict_from_raw_bars(bars)
        verdict = build_verdict(bars, res, model.threshold)
        fig = build_price_chart(bars)
        return verdict, fig
    return predict_ticker


def build_demo(predict_fn):
    with gr.Blocks(title="Stock Direction Predictor") as demo:
        gr.Markdown(
            "# 📈 Stock Direction Predictor\n"
            "Type a ticker (e.g. `AAPL`) for a next-day direction signal from an RF+GBM+XGB ensemble.\n\n"
            "**Not financial advice.** Daily direction is ~coin-flip; this is an experimental learning demo."
        )
        ticker = gr.Textbox(label="Ticker symbol", placeholder="AAPL")
        verdict = gr.Textbox(label="Verdict", lines=5)
        chart = gr.Plot(label="Price — last 6 months")
        ticker.submit(predict_fn, inputs=ticker, outputs=[verdict, chart])
        gr.Button("Predict").click(predict_fn, inputs=ticker, outputs=[verdict, chart])
    return demo


if __name__ == "__main__":
    model = load_model(os.path.join(ASSET_DIR, "ensemble.joblib"))
    predict_fn = make_predict_fn(model, fetch_bars)
    build_demo(predict_fn).launch(server_name="0.0.0.0", server_port=7860)
