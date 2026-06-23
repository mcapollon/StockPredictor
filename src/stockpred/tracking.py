from pathlib import Path
import tempfile
import joblib
import pandas as pd
import mlflow
import mlflow.pyfunc
from mlflow.models import infer_signature

from .config import Config
from .train import run_training
from .serving import StockEnsemblePyfunc

PIP_REQUIREMENTS = [
    "pandas>=2.2",
    "numpy>=1.26",
    "scikit-learn>=1.5",
    "xgboost>=2.1",
    "joblib>=1.4",
    "mlflow>=2.15",
]


def track_training(
    cfg: Config,
    model_dir: str | Path,
    tracking_uri: str = "sqlite:///mlflow.db",
    experiment: str = "stock-direction",
    run_name: str = "ensemble",
    register_as: str = "stock-direction-ensemble",
) -> dict:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)

    result = run_training(cfg, model_dir=model_dir)
    model = result.model

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_param("cutoff", cfg.cutoff)
        mlflow.log_param("target_horizon", cfg.target_horizon)
        mlflow.log_param("threshold", cfg.threshold)
        mlflow.log_param("random_state", cfg.random_state)
        mlflow.log_param("n_features", len(result.feature_cols))
        mlflow.log_param("models", "rf+gbm+xgb")

        for k, v in result.metrics.items():
            mlflow.log_metric(k, float(v))

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)

            # artifact: feature importances (from the XGB member)
            importances = pd.DataFrame({
                "feature": result.feature_cols,
                "xgb_importance": model.models["xgb"].feature_importances_,
            }).sort_values("xgb_importance", ascending=False)
            csv_path = td / "feature_importance.csv"
            importances.to_csv(csv_path, index=False)
            mlflow.log_artifact(str(csv_path))

            # bundle the fitted model and log it as a pyfunc
            ens_path = td / "ensemble.joblib"
            joblib.dump(model, ens_path)

            input_example = result.input_example
            output_example = pd.DataFrame([model.predict_from_raw_bars(input_example)])
            signature = infer_signature(input_example, output_example)

            mlflow.pyfunc.log_model(
                name="model",
                python_model=StockEnsemblePyfunc(),
                artifacts={"ensemble": str(ens_path)},
                signature=signature,
                input_example=input_example,
                pip_requirements=PIP_REQUIREMENTS,
                code_paths=["src/stockpred"],
                registered_model_name=register_as,
            )

        model_uri = f"runs:/{run.info.run_id}/model"
        return {"run_id": run.info.run_id, "model_uri": model_uri}
