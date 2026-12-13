"""Run deterministic inference on a single independent Test episode."""

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from pickle import UnpicklingError
from typing import Any
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from pairs_trading.agents.factory import ALGORITHMS
from pairs_trading.data.preprocessing import load_dataset, select_split
from pairs_trading.environment.trading_env import PairsTradingEnv

from .baseline import BaselineConfig, restore_zscore, target_position
from .metrics import PNL_UNIT


@dataclass(frozen=True)
class BacktestResult:
    trades: pd.DataFrame
    config: dict[str, Any]


StepPolicy = Callable[[np.ndarray, int, float], np.ndarray]


def run_backtest(env: PairsTradingEnv, policy: StepPolicy) -> pd.DataFrame:
    """Execute the same environment step for RL and baseline policies."""
    if env.split != "test":
        raise ValueError("Backtesting requires the independent test split")
    observation, _ = env.reset()
    position = 0.0
    done = False
    step = 0
    while not done:
        action = policy(observation, step, position)
        observation, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        position = info["PositionAfter"]
        step += 1

    trades = env.get_logs()
    trades["EpisodeDone"] = False
    trades.loc[trades.index[-1], "EpisodeDone"] = True
    return trades


def resolve_checkpoint(path: str | Path) -> Path:
    """A Phase 4 run directory resolves exclusively to best_model.zip."""
    checkpoint = Path(path).resolve()
    if checkpoint.is_dir():
        checkpoint = checkpoint / "best_model.zip"
    if checkpoint.suffix.lower() != ".zip" or not checkpoint.is_file():
        raise ValueError(f"Checkpoint must point to an existing SB3 model ZIP: {checkpoint}")
    return checkpoint


def _check_training_manifest(
    checkpoint: Path, algorithm: str, env: PairsTradingEnv, dataset_metadata: dict
) -> Path | None:
    manifest_path = checkpoint.with_name("run_config.json")
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("algorithm") != algorithm:
        raise ValueError(f"Checkpoint algorithm does not match {algorithm}: {manifest_path}")
    training_data = manifest.get("dataset")
    if not isinstance(training_data, dict) or training_data.get("observation_columns") != list(env.obs_columns):
        raise ValueError("Checkpoint observation columns do not match PreparedDataset")
    training_metadata = training_data.get("metadata")
    keys = ("schema_version", "spread_unit", "pair", "scaler", "features")
    if not isinstance(training_metadata, dict) or any(
        training_metadata.get(key) != dataset_metadata.get(key) for key in keys
    ):
        raise ValueError("Checkpoint training transforms do not match PreparedDataset metadata")
    return manifest_path


def load_checkpoint(algorithm: str, checkpoint: Path, env: PairsTradingEnv):
    """Load the policy without attaching the Test environment to the model."""
    try:
        model = ALGORITHMS[algorithm].load(checkpoint, device="cpu")
    except (
        AssertionError, AttributeError, BadZipFile, EOFError, KeyError,
        RuntimeError, TypeError, UnpicklingError, ValueError,
    ) as error:
        raise ValueError(f"Cannot load {algorithm.upper()} checkpoint {checkpoint}: {error}") from error
    if model.observation_space != env.observation_space or model.action_space != env.action_space:
        raise ValueError(f"Checkpoint observation or action space does not match Test environment: {checkpoint}")
    return model


def evaluate_strategy(
    algorithm: str,
    dataset_path: str | Path,
    environment_path: str | Path,
    *,
    checkpoint: str | Path | None = None,
    baseline_config: str | Path | None = None,
) -> BacktestResult:
    """Load and evaluate one strategy, retaining the exact test protocol."""
    return evaluate_strategies(
        dataset_path, environment_path, {algorithm: checkpoint}, baseline_config=baseline_config
    )[algorithm]


def evaluate_strategies(
    dataset_path: str | Path,
    environment_path: str | Path,
    strategies: dict[str, str | Path | None],
    *,
    baseline_config: str | Path | None = None,
) -> dict[str, BacktestResult]:
    """Share one Test dataset across strategies and reset independent environments."""
    if not strategies or strategies.keys() - (ALGORITHMS.keys() | {"baseline"}):
        raise ValueError("Choose ppo, sac or baseline")
    if ("baseline" in strategies) != (baseline_config is not None):
        raise ValueError("Set a baseline YAML only when evaluating the baseline")
    if strategies.get("baseline") is not None:
        raise ValueError("Baseline does not accept a checkpoint")
    checkpoints = {}
    for algorithm in strategies.keys() - {"baseline"}:
        path = strategies[algorithm]
        if path is None:
            raise ValueError(f"{algorithm.upper()} requires a checkpoint or a training run directory")
        checkpoints[algorithm] = resolve_checkpoint(path)
    if len(checkpoints) > 1:
        names = {path.name for path in checkpoints.values()}
        if names not in ({"best_model.zip"}, {"final_model.zip"}):
            raise ValueError("Comparison requires the same checkpoint policy for PPO and SAC: best or final")

    dataset_path = Path(dataset_path).resolve()
    if dataset_path.suffix.lower() != ".npz" or not dataset_path.is_file():
        raise ValueError(f"PreparedDataset must point to an existing NPZ file: {dataset_path}")
    try:
        dataset = load_dataset(dataset_path)
    except (BadZipFile, EOFError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid PreparedDataset {dataset_path}: {error}") from error
    test = select_split(dataset, "test")
    environment_path = Path(environment_path).resolve()
    results = {}
    for algorithm in strategies:
        env = PairsTradingEnv.from_config(test, environment_path)
        config = {
            "schema_version": 1,
            "strategy": algorithm,
            "dataset": str(dataset_path),
            "dataset_schema_version": dataset.metadata.get("schema_version"),
            "pair": dataset.metadata.get("pair"),
            "spread_unit": dataset.metadata.get("spread_unit", "log_price_residual"),
            "pnl_unit": PNL_UNIT,
            "split": test.split,
            "start": str(test.dates[0]),
            "end": str(test.dates[-1]),
            "observation_columns": list(env.obs_columns),
            "environment_config": str(environment_path),
            "environment": {"cost_rate": env.cost_rate, "max_position": env.max_position},
            "checkpoint": None,
            "baseline": None,
            "deterministic": True,
        }
        try:
            if algorithm == "baseline":
                baseline = BaselineConfig.from_yaml(baseline_config)
                zscores = restore_zscore(test, dataset.metadata, baseline.zscore_column)
                config["baseline"] = {"path": str(Path(baseline_config).resolve()), **asdict(baseline)}

                def policy(_observation, index, position):
                    target = target_position(zscores[index], position, env.max_position, baseline)
                    return np.array([target])

            else:
                checkpoint = checkpoints[algorithm]
                manifest = _check_training_manifest(checkpoint, algorithm, env, dataset.metadata)
                model = load_checkpoint(algorithm, checkpoint, env)
                config["checkpoint"] = str(checkpoint)
                config["training_manifest"] = str(manifest) if manifest else None

                def policy(observation, _index, _position):
                    action, _ = model.predict(observation, deterministic=True)
                    return action

            trades = run_backtest(env, policy)
        finally:
            env.close()
        results[algorithm] = BacktestResult(trades, config)
    return results
