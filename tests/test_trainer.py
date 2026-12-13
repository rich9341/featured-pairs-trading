from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

from pairs_trading.agents import trainer
from pairs_trading.agents.factory import create_model
from pairs_trading.data.preprocessing import load_dataset, save_dataset, select_split
from pairs_trading.data.schemas import PreparedDataset
from pairs_trading.environment.trading_env import PairsTradingEnv


ENVIRONMENT_CONFIG = Path(__file__).resolve().parents[1] / "configs/environment.yaml"
PPO_PARAMS = {
    "n_steps": 4, "batch_size": 2, "n_epochs": 1,
    "policy_kwargs": {"net_arch": {"pi": [8], "vf": [8]}},
}
SAC_PARAMS = {
    "buffer_size": 16, "learning_starts": 1, "batch_size": 2,
    "policy_kwargs": {"net_arch": {"pi": [8], "qf": [8]}},
}


@pytest.fixture(scope="module", autouse=True)
def limit_torch_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def dataset_path(tmp_path):
    path = tmp_path / "prepared.npz"
    dataset = PreparedDataset(
        dates=np.arange("2024-01-01", "2024-01-13", dtype="datetime64[D]"),
        raw_spread=np.array([0, .01, .02, .01, .03, .01, .03, .01, .04, 1, 2, 3]),
        obs_matrix=np.linspace(-1, 1, 24).reshape(12, 2),
        obs_columns=("feature_a", "feature_b"),
        split=np.repeat(["train", "validation", "test"], [5, 4, 3]),
        metadata={"schema_version": 1, "spread_unit": "log_price_residual"},
    )
    save_dataset(dataset, path)
    return path


@pytest.fixture
def market_env(dataset_path):
    return PairsTradingEnv(select_split(load_dataset(dataset_path), "train"))


@pytest.mark.parametrize(("algorithm", "params", "model_type"), [("ppo", PPO_PARAMS, PPO), ("sac", SAC_PARAMS, SAC)])
def test_factory(market_env, algorithm, params, model_type):
    original = deepcopy(params)
    model = create_model(algorithm, market_env, params, seed=23)
    assert isinstance(model, model_type)
    assert model.seed == 23
    assert model.policy.net_arch == params["policy_kwargs"]["net_arch"]
    assert params == original


@pytest.mark.parametrize(
    ("algorithm", "params", "seed", "error"),
    [
        ("dqn", {}, 0, "algorithm"),
        ("ppo", {"buffer_size": 64}, 0, "buffer_size"),
        ("ppo", {"batch_size": 1}, 0, "batch_size"),
        ("ppo", {"learning_rate": float("nan")}, 0, "learning_rate"),
        ("ppo", {"policy_kwargs": {"net_arch": [-1]}}, 0, "net_arch"),
        ("sac", {"ent_coef": "auto_-1"}, 0, "ent_coef"),
        ("sac", {"learning_starts": -1}, 0, "learning_starts"),
        ("sac", {}, -1, "seed"),
    ],
)
def test_invalid_model_configuration(market_env, algorithm, params, seed, error):
    with pytest.raises(ValueError, match=error):
        create_model(algorithm, market_env, params, seed=seed)


@pytest.mark.parametrize(
    ("algorithm", "params", "model_type", "eval_freq", "actual_steps"),
    [("ppo", PPO_PARAMS, PPO, 4, 8), ("sac", SAC_PARAMS, SAC, 2, 5), ("sac", SAC_PARAMS, SAC, 50, 5)],
)
def test_training_validation_checkpoints_and_prediction(
    dataset_path, tmp_path, monkeypatch, algorithm, params, model_type, eval_freq, actual_steps
):
    config = tmp_path / "agent.yaml"
    config.write_text(yaml.safe_dump({
        "algorithm": algorithm, "seed": 0, "total_timesteps": 10000,
        "eval_freq": eval_freq, "model": params,
    }), encoding="utf-8")

    environments = {}

    class TrackingEnv(PairsTradingEnv):
        def __init__(self, data, **kwargs):
            super().__init__(data, **kwargs)
            assert data.split in ("train", "validation")
            assert data.split not in environments
            environments[data.split] = []

        def step(self, action):
            result = super().step(action)
            environments[self.split].append(result[-1]["Date"])
            return result

    monkeypatch.setattr(trainer, "PairsTradingEnv", TrackingEnv)
    output = tmp_path / "run"
    manifest_path = trainer.train_agent(
        dataset_path, config, ENVIRONMENT_CONFIG, output, algorithm=algorithm, seed=41, total_timesteps=5
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["algorithm"] == algorithm
    assert manifest["seed"] == 41
    assert manifest["requested_timesteps"] == 5
    assert manifest["actual_timesteps"] == actual_steps
    assert manifest["dataset"]["path"] == str(dataset_path)
    assert manifest["dataset"]["train"]["end"] < manifest["dataset"]["validation"]["start"]
    assert "test" not in manifest["dataset"]
    selection = manifest["selection"]
    evaluations = selection["evaluations"]
    assert selection["split"] == "validation"
    assert selection["episodes_per_evaluation"] == 1
    assert len(evaluations) == (actual_steps - 1) // eval_freq + 1
    assert evaluations[-1]["stage"] == "final"
    assert evaluations[-1]["timesteps"] == actual_steps
    assert selection["best_mean_reward"] == max(row["mean_reward"] for row in evaluations)
    assert len(environments["train"]) == actual_steps
    assert set(environments["train"]) <= {f"2024-01-0{day}" for day in range(1, 5)}
    assert environments["validation"] == ["2024-01-06", "2024-01-07", "2024-01-08"] * len(evaluations)

    data = load_dataset(dataset_path)
    validation_env = Monitor(PairsTradingEnv(select_split(data, "validation")))
    obs, _ = validation_env.reset()
    for key in ("best_model", "final_model"):
        model = model_type.load(output / manifest["outputs"][key], device="cpu")
        action, _ = model.predict(obs, deterministic=True)
        assert action.shape == (1,)
        assert np.isfinite(action).all()
        assert abs(action[0]) <= 1
        assert model._n_updates > 0
        mean, _ = evaluate_policy(model, validation_env, n_eval_episodes=1, deterministic=True)
        expected = selection["best_mean_reward"] if key == "best_model" else evaluations[-1]["mean_reward"]
        assert mean == pytest.approx(expected, abs=1e-8)
    with np.load(output / manifest["outputs"]["validation"], allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored["timesteps"], [row["timesteps"] for row in evaluations])
    assert (output / manifest["outputs"]["progress"]).is_file()

    with pytest.raises(ValueError, match="already exists"):
        trainer.train_agent(dataset_path, config, ENVIRONMENT_CONFIG, output, total_timesteps=5)
    assert manifest_path.is_file()


def test_insufficient_validation_never_starts_training(dataset_path, tmp_path):
    labels = np.repeat(["train", "validation", "test"], [5, 1, 6])
    with np.load(dataset_path) as archive:
        arrays = dict(archive)
    arrays["split"] = labels
    broken = tmp_path / "insufficient.npz"
    np.savez(broken, **arrays)
    config = tmp_path / "agent.yaml"
    config.write_text("algorithm: ppo\ntotal_timesteps: 5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="validation.*2"):
        trainer.train_agent(broken, config, ENVIRONMENT_CONFIG, tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_cli_rejects_algorithm_mismatch(tmp_path, monkeypatch, capsys):
    import runpy
    import sys

    config = tmp_path / "agent.yaml"
    config.write_text("algorithm: ppo\n", encoding="utf-8")
    script = ENVIRONMENT_CONFIG.parents[1] / "scripts/train.py"
    monkeypatch.setattr(sys, "argv", [
        str(script), "--algorithm", "sac", "--config", str(config),
        "--dataset", "data.npz", "--output", str(tmp_path / "run"),
    ])
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(script), run_name="__main__")
    assert error.value.code == 2
    assert "--algorithm must match" in capsys.readouterr().err
