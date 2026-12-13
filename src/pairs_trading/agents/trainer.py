"""Train a policy on Train and select its checkpoint on Validation."""

import json
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import yaml
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from pairs_trading.data.preprocessing import load_dataset, select_split
from pairs_trading.data.schemas import PreparedSplit
from pairs_trading.environment.trading_env import PairsTradingEnv

from .factory import create_model, require_integer


class _ValidationCallback(EvalCallback):
    """Use the same SB3 selection rule at regular intervals and after the final update."""

    def __init__(self, env: Monitor, interval: int, first_trained_step: int, output: Path) -> None:
        super().__init__(
            env, eval_freq=1, n_eval_episodes=1, deterministic=True,
            best_model_save_path=str(output), log_path=str(output / "validation"), verbose=0,
        )
        self.interval = interval
        self.next_evaluation = max(interval, first_trained_step)

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        # The previous rollout's optimizer updates are complete at this point.
        step = self.model.num_timesteps
        if step >= self.next_evaluation:
            self.next_evaluation = (step // self.interval + 1) * self.interval
            self._evaluate()

    def _on_training_end(self) -> None:
        self._evaluate()

    def _evaluate(self) -> None:
        self.num_timesteps = self.model.num_timesteps
        super()._on_step()


def train_agent(
    dataset_path: str | Path,
    config_path: str | Path,
    environment_path: str | Path,
    output_dir: str | Path,
    *,
    algorithm: str | None = None,
    seed: int | None = None,
    total_timesteps: int | None = None,
    tensorboard: bool = False,
) -> Path:
    """Train into a new run directory and return the completed run manifest."""
    config_path = Path(config_path).resolve()
    environment_path = Path(environment_path).resolve()
    dataset_path = Path(dataset_path).resolve()
    output = Path(output_dir).resolve()
    if output.exists():
        raise ValueError(f"Output directory already exists: {output}; choose a new run directory")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError("Agent configuration must be a YAML mapping")

    configured_algorithm = config.get("algorithm")
    if algorithm is not None and algorithm != configured_algorithm:
        raise ValueError("--algorithm must match the algorithm in the agent YAML")
    algorithm = configured_algorithm
    seed = require_integer("seed", config.get("seed", 0) if seed is None else seed, 0, 2**32 - 1)
    total_timesteps = require_integer(
        "total_timesteps", config.get("total_timesteps") if total_timesteps is None else total_timesteps, 1
    )
    eval_freq = require_integer("eval_freq", config.get("eval_freq", 1000), 1)
    if dataset_path.suffix.lower() != ".npz":
        raise ValueError("PreparedDataset path must point to a .npz file")

    dataset = load_dataset(dataset_path)
    train = select_split(dataset, "train")
    validation = select_split(dataset, "validation")
    train_env = Monitor(PairsTradingEnv.from_config(train, environment_path))
    validation_env = Monitor(PairsTradingEnv.from_config(validation, environment_path))
    model_params = config.get("model", {})
    model = create_model(algorithm, train_env, model_params, seed=seed)
    # SAC only updates after collecting more than learning_starts transitions.
    first_trained_step = model.learning_starts + 1 if algorithm == "sac" else 1
    if total_timesteps < first_trained_step:
        raise ValueError("total_timesteps must exceed SAC model.learning_starts to train the policy")

    if tensorboard and find_spec("tensorboard") is None:
        raise ValueError('TensorBoard requires the optional dependency: pip install -e ".[tensorboard]"')

    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise ValueError(f"Output directory already exists: {output}; choose a new run directory") from error

    callback = _ValidationCallback(validation_env, eval_freq, first_trained_step, output)
    formats = ["csv", "tensorboard"] if tensorboard else ["csv"]
    logger = configure(str(output / "logs"), format_strings=formats)
    try:
        model.set_logger(logger)
        model.learn(total_timesteps=total_timesteps, callback=callback)
        model.save(str(output / "final_model.zip"))
    finally:
        logger.close()
        train_env.close()
        callback.eval_env.close()

    evaluations = [
        {
            "timesteps": step,
            "stage": "final" if i == len(callback.evaluations_timesteps) - 1 else "periodic",
            "mean_reward": float(sum(rewards) / len(rewards)),
            "episode_length": lengths[0],
        }
        for i, (step, rewards, lengths) in enumerate(zip(
            callback.evaluations_timesteps, callback.evaluations_results, callback.evaluations_length,
            strict=True,
        ))
    ]
    manifest = {
        "schema_version": 1,
        "versions": {
            name: version(name) for name in ("featured-pairs-trading", "stable-baselines3", "gymnasium", "torch")
        },
        "algorithm": algorithm,
        "seed": seed,
        "requested_timesteps": total_timesteps,
        "actual_timesteps": model.num_timesteps,
        "agent_config": str(config_path),
        "environment_config": str(environment_path),
        "model": model_params,
        "policy": "MlpPolicy",
        "device": str(model.device),
        "dataset": {
            "path": str(dataset_path),
            "metadata": dataset.metadata,
            "observation_columns": train_env.unwrapped.obs_columns,
            "train": _split_info(train),
            "validation": _split_info(validation),
        },
        "environment": {
            "tcost_bp": train_env.unwrapped.cost_rate * 10_000,
            "max_position": train_env.unwrapped.max_position,
        },
        "selection": {
            "split": "validation",
            "metric": "mean_episode_reward",
            "episodes_per_evaluation": 1,
            "deterministic": True,
            "eval_freq": eval_freq,
            "best_mean_reward": callback.best_mean_reward,
            "evaluations": evaluations,
        },
        "outputs": {
            "best_model": "best_model.zip",
            "final_model": "final_model.zip",
            "validation": "validation/evaluations.npz",
            "progress": "logs/progress.csv",
            "tensorboard": "logs" if tensorboard else None,
        },
    }
    manifest_path = output / "run_config.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest_path


def _split_info(split: PreparedSplit) -> dict[str, int | str]:
    return {"rows": len(split.dates), "start": str(split.dates[0]), "end": str(split.dates[-1])}
