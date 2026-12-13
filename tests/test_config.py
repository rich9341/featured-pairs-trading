from pathlib import Path

import pytest
import yaml


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_data_config():
    data = yaml.safe_load((CONFIGS / "data.yaml").read_text(encoding="utf-8"))
    assert data["source"]["type"] == "csv"
    assert data["source"]["path"]
    assert data["pair"]["symbol_a"] != data["pair"]["symbol_b"]
    assert set(data["split"]) == {"train", "validation", "test"}
    assert all(fraction > 0 for fraction in data["split"].values())
    assert sum(data["split"].values()) == pytest.approx(1)


def test_environment_config():
    config = yaml.safe_load((CONFIGS / "environment.yaml").read_text(encoding="utf-8"))
    assert config["max_position"] > 0
    assert config["tcost_bp"] >= 0


@pytest.mark.parametrize("algorithm", ["ppo", "sac"])
def test_model_config(algorithm):
    config = yaml.safe_load((CONFIGS / f"{algorithm}.yaml").read_text(encoding="utf-8"))
    assert config["algorithm"] == algorithm
    assert config["total_timesteps"] > 0
    assert config["model"]["learning_rate"] > 0
    assert config["model"]["batch_size"] > 0
