import joblib
import pandas as pd
import mlflow.pyfunc


class StockEnsemblePyfunc(mlflow.pyfunc.PythonModel):
    """MLflow wrapper around a fitted StockEnsembleModel.

    Input: raw OHLCV bars for ONE symbol (>=60 rows, columns
    symbol/date/open/high/low/close/adj_close/volume). `date` may be datetime or string.
    Output: one-row DataFrame {symbol, signal, ensemble_prob} for the latest bar.
    """

    def load_context(self, context):
        self.model = joblib.load(context.artifacts["ensemble"])

    def predict(self, context, model_input):
        df = model_input.copy()
        df["date"] = pd.to_datetime(df["date"])
        result = self.model.predict_from_raw_bars(df)
        return pd.DataFrame([result], columns=["symbol", "signal", "ensemble_prob"])
