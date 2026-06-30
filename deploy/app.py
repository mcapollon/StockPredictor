import os
import joblib
import pandas as pd
import gradio as gr

ASSET_DIR = os.path.dirname(os.path.abspath(__file__))


def load_assets(model_path, sample_path):
    model = joblib.load(model_path)
    sample = pd.read_csv(sample_path)
    sample["date"] = pd.to_datetime(sample["date"])
    return model, sample


def make_predict_fn(model, sample):
    def predict_symbol(symbol):
        bars = sample[sample["symbol"] == symbol]
        if len(bars) < 60:
            return f"Not enough data for {symbol} (need >=60 bars)."
        res = model.predict_from_raw_bars(bars)
        label = "🟢 BUY" if res["signal"] == 1 else "⚪ NO SIGNAL"
        return f"{label}  —  ensemble prob {res['ensemble_prob']:.3f}"
    return predict_symbol


def build_demo(predict_fn, symbols):
    with gr.Blocks(title="Stock Direction Predictor") as demo:
        gr.Markdown(
            "# 📈 Stock Direction Predictor\n"
            "Pick a symbol to get a next-day direction signal from an RF+GBM+XGB ensemble.\n\n"
            "**Not financial advice.** Daily direction is ~coin-flip; this is a learning demo."
        )
        symbol = gr.Dropdown(choices=symbols, label="Symbol", value=symbols[0])
        out = gr.Textbox(label="Next-day signal")
        gr.Button("Predict").click(predict_fn, inputs=symbol, outputs=out)
    return demo


if __name__ == "__main__":
    model, sample = load_assets(
        os.path.join(ASSET_DIR, "ensemble.joblib"),
        os.path.join(ASSET_DIR, "sample_bars.csv"),
    )
    predict_fn = make_predict_fn(model, sample)
    symbols = sorted(sample["symbol"].unique().tolist())
    build_demo(predict_fn, symbols).launch(server_name="0.0.0.0", server_port=7860)
