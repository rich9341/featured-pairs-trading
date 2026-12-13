from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from stable_baselines3.common.base_class import BaseAlgorithm

from pairs_trading.agents.trainer import train_agent
from pairs_trading.data.preprocessing import load_dataset, save_dataset, select_split
from pairs_trading.data.schemas import PreparedDataset
from pairs_trading.environment.trading_env import PairsTradingEnv
from pairs_trading.evaluation import backtester
from pairs_trading.evaluation.baseline import BaselineConfig, restore_zscore, target_position
from pairs_trading.evaluation.metrics import compute_metrics, cumulative_pnl
from pairs_trading.evaluation.reporting import write_comparison, write_evaluation


ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENT = ROOT / "configs/environment.yaml"
BASELINE = ROOT / "examples/baseline.yaml"


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    directory = tmp_path_factory.mktemp("evaluation")
    path = directory / "dataset.npz"
    zscores = np.array([0, 1, -1, 0, 1, 0, 1, -1, 2.5, 1, 0.49, -2.5, -0.49, 0])
    data = PreparedDataset(
        dates=np.arange("2024-01-01", "2024-01-15", dtype="datetime64[D]"),
        raw_spread=np.array([0, .03, .02, .04, .05, .01, .03, .01, 0, .10, .05, .20, .35, .40]),
        obs_matrix=((zscores - 2) / 3).reshape(-1, 1),
        obs_columns=("z5",),
        split=np.repeat(["train", "validation", "test"], [5, 3, 6]),
        metadata={
            "schema_version": 1, "spread_unit": "log_price_residual",
            "scaler": {"mean": [2], "scale": [3]},
        },
    )
    save_dataset(data, path)
    return path


@pytest.fixture(scope="module")
def checkpoints(prepared):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        runs = {}
        for algorithm, params in (
            ("ppo", {"n_steps": 4, "batch_size": 2, "n_epochs": 1}),
            ("sac", {"buffer_size": 16, "learning_starts": 1, "batch_size": 2}),
        ):
            config = prepared.parent / f"{algorithm}.yaml"
            config.write_text(yaml.safe_dump({
                "algorithm": algorithm, "total_timesteps": 4, "eval_freq": 20,
                "model": {**params, "policy_kwargs": {"net_arch": [8]}},
            }), encoding="utf-8")
            output = prepared.parent / algorithm
            train_agent(prepared, config, ENVIRONMENT, output)
            runs[algorithm] = output
        yield runs
    finally:
        torch.set_num_threads(previous)


def test_metrics_against_hand_calculation():
    trades = pd.DataFrame({
        "Date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
        "NextDate": ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
        "NetPnL": [-1, 3, -4, 1],
        "PositionBefore": [0, 1, 1, -1],
        "PositionAfter": [1, 1, -1, 0],
        "TransactionCost": [0.1, 0, 0.2, 0.1],
    })
    curve = cumulative_pnl(trades)
    np.testing.assert_array_equal(curve["CumulativeSpreadPnL"], [0, -1, 2, -2, -1])
    np.testing.assert_array_equal(curve["DrawdownSpreadPnL"], [0, 1, 0, 4, 3])
    stats = compute_metrics(trades)
    assert stats == pytest.approx({
        "total_spread_pnl": -1, "mean_step_spread_pnl": -0.25,
        "step_spread_pnl_std": np.sqrt(8.916666666666666),
        "spread_pnl_sharpe_like_unannualized": -0.25 / np.sqrt(8.916666666666666),
        "max_drawdown_spread_pnl": 4, "win_rate": .5, "total_turnover": 4,
        "position_changes": 3, "total_transaction_cost_spread_pnl": .4, "episode_length": 4,
    })
    short = compute_metrics(trades.iloc[:1])
    assert short["max_drawdown_spread_pnl"] == 1
    assert np.isnan(short["step_spread_pnl_std"])
    assert np.isnan(short["spread_pnl_sharpe_like_unannualized"])
    assert np.isnan(compute_metrics(trades.assign(NetPnL=0))["spread_pnl_sharpe_like_unannualized"])


@pytest.mark.parametrize(("zscore", "previous", "expected"), [
    (2.01, 0, -1), (-2.01, 0, 1), (2.0, 0, 0), (-2.0, 0, 0),
    (.5, -1, 0), (-.5, 1, 0), (1.0, -1, -1), (-1.0, 1, 1),
    (-3.0, -1, 1), (3.0, 1, -1),
])
def test_baseline_rules(zscore, previous, expected):
    assert target_position(zscore, previous, 1, BaselineConfig("z5", 2, .5)) == expected


def test_restore_zscore_and_cost(prepared):
    dataset = load_dataset(prepared)
    test = select_split(dataset, "test")
    values = restore_zscore(test, dataset.metadata, "z5")
    np.testing.assert_allclose(values, [2.5, 1, .49, -2.5, -.49, 0], atol=1e-14)
    assert not np.allclose(values, test.obs_matrix[:, 0])
    result = backtester.evaluate_strategy("baseline", prepared, ENVIRONMENT, baseline_config=BASELINE)
    assert result.trades["PositionAfter"].tolist() == [-1, -1, 0, 1, 0]
    expected = backtester.run_backtest(
        PairsTradingEnv.from_config(test, ENVIRONMENT),
        lambda _obs, step, _position: np.array([[-1, -1, 0, 1, 0][step]]),
    )
    pd.testing.assert_frame_equal(result.trades, expected)
    np.testing.assert_allclose(result.trades["TransactionCost"], [.0001, 0, .0001, .0001, .0001])


@pytest.mark.parametrize("metadata", [{}, {"scaler": {"mean": [1, 2], "scale": [1, 2]}},
                                      {"scaler": {"mean": [1], "scale": [0]}}])
def test_missing_or_invalid_scaler_fails(prepared, metadata):
    data = select_split(load_dataset(prepared), "test")
    with pytest.raises(ValueError, match="scaler"):
        restore_zscore(data, metadata, "z5")


@pytest.mark.parametrize("algorithm", ["ppo", "sac"])
def test_checkpoint_test_only_and_frozen(prepared, checkpoints, algorithm, monkeypatch):
    actual_loader = backtester.load_checkpoint
    actual_select = backtester.select_split
    model_path = checkpoints[algorithm] / "best_model.zip"
    original_hash = sha256(model_path.read_bytes()).hexdigest()
    selected = []
    loaded = []

    def select(data, split):
        selected.append(split)
        return actual_select(data, split)

    def load(name, path, env):
        model = actual_loader(name, path, env)
        assert model.get_env() is None
        state = {key: value.clone() for key, value in model.policy.state_dict().items()}
        loaded.append((model, state))
        actual_predict = model.predict

        def predict(obs, *, deterministic):
            assert deterministic is True
            return actual_predict(obs, deterministic=deterministic)

        monkeypatch.setattr(model, "predict", predict)
        return model

    def no_training(*_args, **_kwargs):
        pytest.fail("Evaluation attempted to train or select a checkpoint")

    monkeypatch.setattr(backtester, "load_checkpoint", load)
    monkeypatch.setattr(backtester, "select_split", select)
    monkeypatch.setattr(BaseAlgorithm, "learn", no_training)
    result = backtester.evaluate_strategy(algorithm, prepared, ENVIRONMENT, checkpoint=checkpoints[algorithm])
    assert selected == ["test"]
    assert len(loaded) == 1
    model, state = loaded[0]
    for name, tensor in model.policy.state_dict().items():
        torch.testing.assert_close(state[name], tensor, rtol=0, atol=0)
    assert sha256(model_path.read_bytes()).hexdigest() == original_hash
    assert result.config["checkpoint"] == str(model_path)
    assert result.trades["Date"].tolist() == [f"2024-01-{day:02}" for day in range(9, 14)]
    assert result.trades["NextDate"].iloc[-1] == "2024-01-14"
    assert result.trades["EpisodeDone"].tolist() == [False, False, False, False, True]
    np.testing.assert_array_equal(result.trades["Reward"], result.trades["NetPnL"])
    np.testing.assert_allclose(
        result.trades["TransactionCost"],
        .0001 * (result.trades["PositionAfter"] - result.trades["PositionBefore"]).abs(),
    )


@pytest.fixture
def results(prepared, checkpoints):
    return backtester.evaluate_strategies(prepared, ENVIRONMENT, {
        **checkpoints, "baseline": None,
    }, baseline_config=BASELINE)


def test_comparison_reports_and_no_overwrite(results, tmp_path):
    output = tmp_path / "comparison"
    comparison = write_comparison(results, output)
    report = pd.read_csv(comparison)
    assert report["strategy"].tolist() == ["ppo", "sac", "baseline"]
    assert report["start"].unique().tolist() == ["2024-01-09"]
    assert report["end"].unique().tolist() == ["2024-01-14"]
    assert report["episode_length"].tolist() == [5, 5, 5]
    assert report["pnl_unit"].unique().tolist() == ["log_spread_pnl"]
    for strategy in results:
        folder = output / strategy
        assert {path.name for path in folder.iterdir()} == {
            "trades.csv", "metrics.csv", "cumulative_pnl.csv", "evaluation_config.json",
        }
        trades = pd.read_csv(folder / "trades.csv")
        curve = pd.read_csv(folder / "cumulative_pnl.csv")
        config = json.loads((folder / "evaluation_config.json").read_text(encoding="utf-8"))
        assert pd.api.types.is_float_dtype(trades["NetPnL"])
        assert pd.api.types.is_bool_dtype(trades["EpisodeDone"])
        assert curve["Date"].iloc[0] == config["start"]
        assert curve["CumulativeSpreadPnL"].iloc[-1] == pytest.approx(trades["NetPnL"].sum())
        assert config["environment"] == {"cost_rate": .0001, "max_position": 1}
        assert config["split"] == "test"
    original = comparison.read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        write_comparison(results, output)
    with pytest.raises(ValueError, match="already exists"):
        write_evaluation(results["ppo"], output / "ppo")
    assert comparison.read_bytes() == original


def test_misaligned_dates_rejected(results, tmp_path):
    trades = results["sac"].trades.copy()
    trades.loc[0, "NextDate"] = "2099-01-01"
    results["sac"] = replace(results["sac"], trades=trades)
    with pytest.raises(ValueError, match="dates.*differ"):
        write_comparison(results, tmp_path / "comparison")
    assert not (tmp_path / "comparison").exists()


def test_invalid_inputs(prepared, checkpoints, tmp_path):
    with pytest.raises(ValueError, match="existing NPZ"):
        backtester.evaluate_strategy("baseline", tmp_path / "no.npz", ENVIRONMENT, baseline_config=BASELINE)
    with pytest.raises(ValueError, match="existing SB3 model ZIP"):
        backtester.evaluate_strategy("ppo", prepared, ENVIRONMENT, checkpoint=tmp_path / "bad.zip")
    bad_model = tmp_path / "bad.zip"
    bad_model.write_bytes(b"not a ZIP")
    with pytest.raises(ValueError, match="Cannot load PPO checkpoint"):
        backtester.evaluate_strategy("ppo", prepared, ENVIRONMENT, checkpoint=bad_model)
    bad_dataset = tmp_path / "bad.npz"
    bad_dataset.write_bytes(b"not an NPZ")
    with pytest.raises(ValueError, match="Invalid PreparedDataset"):
        backtester.evaluate_strategy("baseline", bad_dataset, ENVIRONMENT, baseline_config=BASELINE)
    with pytest.raises(ValueError, match="algorithm does not match"):
        backtester.evaluate_strategy("ppo", prepared, ENVIRONMENT, checkpoint=checkpoints["sac"])
    with pytest.raises(ValueError, match="same checkpoint policy"):
        backtester.evaluate_strategies(prepared, ENVIRONMENT, {
            "ppo": checkpoints["ppo"] / "final_model.zip", "sac": checkpoints["sac"],
        })
    train = select_split(load_dataset(prepared), "train")
    with pytest.raises(ValueError, match="test split"):
        backtester.run_backtest(PairsTradingEnv(train), lambda *_args: np.zeros(1))


def test_cli_compare(prepared, checkpoints, tmp_path, monkeypatch):
    script = ROOT / "scripts/evaluate.py"
    output = tmp_path / "comparison"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        str(script), "--algorithm", "compare", "--dataset", str(prepared),
        "--ppo-model", str(checkpoints["ppo"]), "--sac-model", str(checkpoints["sac"]),
        "--baseline-config", str(BASELINE), "--output", str(output),
    ])
    runpy.run_path(str(script), run_name="__main__")
    assert (output / "comparison.csv").is_file()
