from pathlib import Path
from stockpred.config import load_config


def test_load_config_reads_fields(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "data_path: Data/sample.csv\n"
        "cutoff: '2022-01-01'\n"
        "horizons: [1, 3, 5, 7]\n"
        "target_horizon: 1\n"
        "threshold: 0.575\n"
        "random_state: 42\n"
    )
    cfg = load_config(cfg_file)
    assert cfg.cutoff == "2022-01-01"
    assert cfg.horizons == [1, 3, 5, 7]
    assert cfg.target_horizon == 1
    assert cfg.threshold == 0.575
    assert cfg.random_state == 42
