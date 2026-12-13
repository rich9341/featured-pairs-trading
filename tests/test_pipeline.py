import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from pairs_trading.agents import trainer
from pairs_trading.agents.factory import ALGORITHMS
from pairs_trading.data.preprocessing import load_dataset, select_split
from pairs_trading.environment.trading_env import PairsTradingEnv
from pairs_trading.evaluation import backtester
from pairs_trading.pipeline.runner import ExperimentError, run_experiment


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
DATA_CONFIG = EXAMPLES / "sample_pair.yaml"
ENV_CONFIG = ROOT / "configs/environment.yaml"
BASELINE_CONFIG = EXAMPLES / "baseline.yaml"
AGENT_CONFIGS = {algorithm: EXAMPLES / f"{algorithm}.yaml" for algorithm in ("ppo", "sac")}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_pipeline_completes_both_runs_and_artifacts(tmp_path, monkeypatch):
    split_calls = []
    select_for_training = trainer.select_split
    select_for_evaluation = backtester.select_split

    def train_split(dataset, split):
        split_calls.append(("trainer", split))
        return select_for_training(dataset, split)

    def evaluate_split(dataset, split):
        split_calls.append(("backtester", split))
        return select_for_evaluation(dataset, split)

    monkeypatch.setattr(trainer, "select_split", train_split)
    monkeypatch.setattr(backtester, "select_split", evaluate_split)

    output = tmp_path / "experiment"
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        manifest_path = run_experiment(
            DATA_CONFIG, ENV_CONFIG, BASELINE_CONFIG, output,
            agent_configs=AGENT_CONFIGS, seed=21, total_timesteps=8,
        )
    finally:
        torch.set_num_threads(threads)

    assert split_calls == [
        ("trainer", "train"), ("trainer", "validation"),
        ("trainer", "train"), ("trainer", "validation"), ("backtester", "test"),
    ]
    assert manifest_path == output / "run_config.json"
    manifest = _read_json(manifest_path)
    assert manifest["status"] == "completed"
    assert set(manifest["stages"]) == {"configuration", "prepare_data", "train_ppo", "train_sac", "evaluation"}
    assert set(manifest["stages"].values()) == {"completed"}
    assert manifest["selection_split"] == "validation"
    assert manifest["evaluation_split"] == "test"
    assert Path(manifest["source"]["path"]) == EXAMPLES / "sample_pair.csv"
    for name, original in {
        "data": DATA_CONFIG, "environment": ENV_CONFIG, "baseline": BASELINE_CONFIG, **AGENT_CONFIGS,
    }.items():
        information = manifest["configs"][name]
        assert Path(information["source"]) == original
        snapshot = output / information["snapshot"]
        original_config = yaml.safe_load(original.read_text(encoding="utf-8-sig"))
        stored_config = yaml.safe_load(snapshot.read_text(encoding="utf-8-sig"))
        if name == "data":
            assert stored_config["source"]["type"] == original_config["source"]["type"]
            assert stored_config["pair"] == original_config["pair"]
        else:
            assert stored_config == original_config

    artifacts = manifest["artifacts"]
    dataset_path = output / artifacts["prepared_dataset"]
    assert dataset_path == output / "prepared/dataset.npz"
    dataset = load_dataset(dataset_path)
    assert dataset.obs_matrix.shape == (44, 20)
    assert [np.count_nonzero(dataset.split == split) for split in ("train", "validation", "test")] == [29, 7, 8]
    test = select_split(dataset, "test")
    observation, _ = PairsTradingEnv(test).reset()
    assert set(artifacts["models"]) == {"ppo", "sac"}
    assert set(artifacts["evaluation"]) == {"ppo", "sac", "baseline"}

    for algorithm, entry in artifacts["models"].items():
        model_manifest_path = output / entry["manifest"]
        assert model_manifest_path == output / "models" / algorithm / "run_config.json"
        model_manifest = _read_json(model_manifest_path)
        assert model_manifest["algorithm"] == algorithm
        assert Path(model_manifest["dataset"]["path"]) == dataset_path
        assert Path(model_manifest["agent_config"]) == output / manifest["configs"][algorithm]["snapshot"]
        assert Path(model_manifest["environment_config"]) == output / manifest["configs"]["environment"]["snapshot"]
        assert model_manifest["dataset"]["train"]["end"] < model_manifest["dataset"]["validation"]["start"]
        assert model_manifest["dataset"]["validation"]["end"] < str(test.dates[0])
        assert "test" not in model_manifest["dataset"]
        assert model_manifest["selection"]["split"] == "validation"
        for key, expected in (("seed", 21), ("requested_timesteps", 8), ("actual_timesteps", 8)):
            assert entry[key] == model_manifest[key] == expected

        model_folder = model_manifest_path.parent
        assert output / entry["checkpoint"] == model_folder / "best_model.zip"
        for key in ("best_model", "final_model"):
            model = ALGORITHMS[algorithm].load(model_folder / model_manifest["outputs"][key], device="cpu")
            action, _ = model.predict(observation, deterministic=True)
            assert action.shape == (1,)
            assert np.isfinite(action).all()
        with np.load(model_folder / model_manifest["outputs"]["validation"], allow_pickle=False) as validation:
            assert validation["results"].shape[1] == 1
            assert validation["timesteps"][-1] == 8
        assert not pd.read_csv(model_folder / model_manifest["outputs"]["progress"]).empty

    for strategy, relative_config in artifacts["evaluation"].items():
        config_path = output / relative_config
        assert config_path == output / "evaluation" / strategy / "evaluation_config.json"
        evaluation_config = _read_json(config_path)
        assert evaluation_config["split"] == "test"
        assert Path(evaluation_config["dataset"]) == dataset_path
        assert Path(evaluation_config["environment_config"]) == output / manifest["configs"]["environment"]["snapshot"]
        if strategy == "baseline":
            assert evaluation_config["checkpoint"] is None
            assert evaluation_config["baseline"]["zscore_column"] == "z5"
            assert Path(evaluation_config["baseline"]["path"]) == output / manifest["configs"]["baseline"]["snapshot"]
        else:
            assert Path(evaluation_config["checkpoint"]) == output / artifacts["models"][strategy]["checkpoint"]

        trades = pd.read_csv(config_path.with_name("trades.csv"))
        cumulative = pd.read_csv(config_path.with_name("cumulative_pnl.csv"))
        metrics = pd.read_csv(config_path.with_name("metrics.csv"))
        assert trades["Date"].tolist() == test.dates[:-1].astype(str).tolist()
        assert trades["NextDate"].tolist() == test.dates[1:].astype(str).tolist()
        assert metrics["episode_length"].tolist() == [len(test.dates) - 1]
        assert cumulative["CumulativeSpreadPnL"].iloc[-1] == pytest.approx(trades["NetPnL"].sum())
        np.testing.assert_allclose(
            trades["TransactionCost"], 0.0001 * (trades["PositionAfter"] - trades["PositionBefore"]).abs()
        )

    comparison = pd.read_csv(output / artifacts["comparison"])
    assert set(comparison["strategy"]) == {"ppo", "sac", "baseline"}
    assert comparison["split"].unique().tolist() == ["test"]
    assert comparison["start"].unique().tolist() == [str(test.dates[0])]
    assert comparison["end"].unique().tolist() == [str(test.dates[-1])]


def test_pipeline_does_not_overwrite_existing_output(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    original = output / "run_config.json"
    original.write_text('{"status": "previous run"}', encoding="utf-8")
    with pytest.raises(ValueError, match="already exists"):
        run_experiment(DATA_CONFIG, ENV_CONFIG, BASELINE_CONFIG, output, agent_configs=AGENT_CONFIGS)
    assert original.read_text(encoding="utf-8") == '{"status": "previous run"}'
    assert list(output.iterdir()) == [original]


@pytest.mark.parametrize(("problem", "details"), [("missing_config", "pair"), ("short_data", "資料量不足")])
def test_pipeline_records_data_failures_and_stops(tmp_path, problem, details):
    config = yaml.safe_load(DATA_CONFIG.read_text(encoding="utf-8"))
    config["source"]["path"] = str(EXAMPLES / "sample_pair.csv")
    if problem == "missing_config":
        del config["pair"]
    else:
        short_prices = tmp_path / "short.csv"
        pd.read_csv(EXAMPLES / "sample_pair.csv").iloc[:2].to_csv(short_prices, index=False)
        config["source"]["path"] = short_prices.name
    data_config = tmp_path / "data.yaml"
    data_config.write_text(yaml.safe_dump(config), encoding="utf-8")
    output = tmp_path / "failed"
    with pytest.raises(ExperimentError, match=rf"\[prepare_data\].*{details}"):
        run_experiment(data_config, ENV_CONFIG, BASELINE_CONFIG, output, agent_configs=AGENT_CONFIGS)
    manifest = _read_json(output / "run_config.json")
    assert manifest["status"] == "failed"
    assert manifest["failure"]["stage"] == "prepare_data"
    assert details in manifest["failure"]["message"]
    assert manifest["stages"]["prepare_data"] == "failed"
    assert not any(output.glob("models/*"))
    assert not (output / "evaluation").exists()


def test_pipeline_retains_prepared_artifact_on_training_failure(tmp_path):
    output = tmp_path / "failed_training"
    with pytest.raises(ExperimentError, match=r"\[train_ppo\].*--algorithm must match"):
        run_experiment(
            DATA_CONFIG, ENV_CONFIG, BASELINE_CONFIG, output,
            agent_configs={"ppo": AGENT_CONFIGS["sac"]},
        )
    manifest = _read_json(output / "run_config.json")
    assert manifest["status"] == "failed"
    assert manifest["failure"]["stage"] == "train_ppo"
    assert manifest["stages"] == {"configuration": "completed", "prepare_data": "completed", "train_ppo": "failed"}
    assert load_dataset(output / manifest["artifacts"]["prepared_dataset"]).obs_matrix.shape == (44, 20)
    assert not (output / "evaluation").exists()


def test_pipeline_cli_runs_from_outside_the_repository(tmp_path):
    command = [
        sys.executable, str(ROOT / "scripts/run_experiment.py"),
        "--algorithm", "sac", "--data-config", str(DATA_CONFIG),
        "--agent-config", str(AGENT_CONFIGS["sac"]), "--baseline-config", str(BASELINE_CONFIG),
        "--seed", "22", "--timesteps", "8", "--output", "standalone",
    ]
    result = subprocess.run(
        command, cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=120,
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    )
    assert result.returncode == 0, result.stderr
    output = tmp_path / "standalone"
    manifest = _read_json(output / "run_config.json")
    assert manifest["status"] == "completed"
    artifacts = manifest["artifacts"]
    assert set(artifacts["models"]) == {"sac"}
    assert artifacts["models"]["sac"]["seed"] == 22
    assert set(artifacts["evaluation"]) == {"sac", "baseline"}
    assert artifacts["comparison"] is None
    assert (output / artifacts["evaluation"]["baseline"]).is_file()
