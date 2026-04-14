from pathlib import Path

from diffusion_model_score.config import load_config


def test_load_config_resolves_relative_paths() -> None:
    config = load_config(Path("configs/train_example.yaml"))
    assert Path(config["paths"]["data_dir"]).is_absolute()
    assert Path(config["paths"]["manifest_path"]).is_absolute()
