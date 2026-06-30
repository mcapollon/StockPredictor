import argparse
from pathlib import Path
import yaml

from .config import load_config
from .data import load_data
from .train import run_training
from .predict import load_model, score_symbol


def _model_dir(config_path: str) -> Path:
    with open(config_path) as f:
        return Path(yaml.safe_load(f).get("model_dir", "models"))


def main() -> None:
    parser = argparse.ArgumentParser(prog="stockpred")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train and persist the ensemble")
    p_train.add_argument("--config", default="config.yaml")

    p_pred = sub.add_parser("predict", help="Score the latest bars for one symbol")
    p_pred.add_argument("--config", default="config.yaml")
    p_pred.add_argument("--symbol", required=True)

    p_track = sub.add_parser("track", help="Train and log the run to MLflow")
    p_track.add_argument("--config", default="config.yaml")
    p_track.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    p_track.add_argument("--experiment", default="stock-direction")
    p_track.add_argument("--run-name", default="ensemble")
    p_track.add_argument("--register-as", default="stock-direction-ensemble")

    p_export = sub.add_parser("export-space", help="Assemble the Hugging Face Space folder")
    p_export.add_argument("--config", default="config.yaml")
    p_export.add_argument("--out", default="deploy")
    p_export.add_argument("--package-dir", default="src/stockpred")

    args = parser.parse_args()
    cfg = load_config(args.config)
    model_dir = _model_dir(args.config)

    if args.command == "train":
        result = run_training(cfg, model_dir=model_dir)
        print("--- Training complete ---")
        for k, v in result.metrics.items():
            print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
    elif args.command == "predict":
        model = load_model(model_dir)
        df = load_data(cfg.data_path)
        bars = df[df["symbol"] == args.symbol].tail(80)
        if bars.empty:
            raise SystemExit(f"No data for symbol {args.symbol}")
        result = score_symbol(model, bars)
        print(result)
    elif args.command == "track":
        from .tracking import track_training
        out = track_training(
            cfg, model_dir=model_dir,
            tracking_uri=args.tracking_uri,
            experiment=args.experiment,
            run_name=args.run_name,
            register_as=args.register_as,
        )
        print("--- Logged to MLflow ---")
        print(f"run_id: {out['run_id']}")
        print(f"model_uri: {out['model_uri']}")
    elif args.command == "export-space":
        from .spaceutils import build_space_assets
        out = build_space_assets(
            args.out,
            model_path=model_dir / "ensemble.joblib",
            data_path=cfg.data_path,
            package_dir=args.package_dir,
        )
        print(f"Space assets written to {out}/ (ensemble.joblib, stockpred/, sample_bars.csv)")


if __name__ == "__main__":
    main()
