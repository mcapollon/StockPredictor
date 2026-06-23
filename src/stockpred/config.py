from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass
class Config:
    data_path: str
    cutoff: str
    horizons: list[int]
    target_horizon: int
    threshold: float
    random_state: int


def load_config(path: str | Path) -> Config:
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    return Config(
        data_path=raw["data_path"],
        cutoff=str(raw["cutoff"]),
        horizons=list(raw["horizons"]),
        target_horizon=int(raw["target_horizon"]),
        threshold=float(raw["threshold"]),
        random_state=int(raw["random_state"]),
    )
