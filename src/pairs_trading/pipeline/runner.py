"""Orchestrate data preparation, Validation selection and independent Test evaluation."""

import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from shutil import copyfile
from typing import Any

from pairs_trading.agents.factory import require_integer
from pairs_trading.agents.trainer import train_agent
from pairs_trading.data.preprocessing import prepare_from_config, save_dataset
from pairs_trading.evaluation.backtester import evaluate_strategies
from pairs_trading.evaluation.baseline import BaselineConfig
from pairs_trading.evaluation.reporting import write_comparison, write_evaluation


class ExperimentError(RuntimeError):
    """A run could not complete; its manifest records the failed stage."""


def _save_manifest(path: Path, manifest: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


@contextmanager
def _stage(path: Path, manifest: dict, name: str) -> Iterator[None]:
    manifest["stages"][name] = "running"
    _save_manifest(path, manifest)
    try:
        yield
    except Exception as error:
        message = str(error) or type(error).__name__
        manifest.update(status="failed", failure={"stage": name, "message": message})
        manifest["stages"][name] = "failed"
        try:
            _save_manifest(path, manifest)
        except OSError as write_error:
            raise ExperimentError(f"[{name}] {message}; could not update {path}: {write_error}") from error
        raise ExperimentError(f"[{name}] {message} ({path})") from error
    manifest["stages"][name] = "completed"
    _save_manifest(path, manifest)


def _snapshot_configs(output: Path, paths: Mapping[str, Path], manifest: dict) -> dict[str, Path]:
    directory = output / "config"
    directory.mkdir()
    snapshots = {}
    for name, path in paths.items():
        if not path.is_file():
            raise ValueError(f"{name} configuration not found: {path}")
        snapshot = directory / f"{name}.yaml"
        copyfile(path, snapshot)
        snapshots[name] = snapshot
        manifest["configs"][name] = {"source": str(path), "snapshot": snapshot.relative_to(output).as_posix()}
    return snapshots


def _prepare_data(
    config: Path, source_directory: Path, baseline: BaselineConfig, output: Path
) -> tuple[Path, dict]:
    prepared, source = prepare_from_config(config, source_directory=source_directory)
    if baseline.zscore_column not in prepared.obs_columns:
        raise ValueError(f"PreparedDataset does not contain Z-score column {baseline.zscore_column!r}")
    dataset = output / "prepared" / "dataset.npz"
    save_dataset(prepared, dataset)
    return dataset, source


def _train_models(
    algorithms: tuple[str, ...],
    dataset: Path,
    configs: Mapping[str, Path],
    run_manifest: Path,
    manifest: dict,
    *,
    seed: int | None,
    total_timesteps: int | None,
    tensorboard: bool,
) -> dict[str, Path | None]:
    output = run_manifest.parent
    checkpoints: dict[str, Path | None] = {}
    for algorithm in algorithms:
        with _stage(run_manifest, manifest, f"train_{algorithm}"):
            model_manifest = train_agent(
                dataset, configs[algorithm], configs["environment"], output / "models" / algorithm,
                algorithm=algorithm, seed=seed, total_timesteps=total_timesteps, tensorboard=tensorboard,
            )
            model_run = json.loads(model_manifest.read_text(encoding="utf-8"))
            checkpoint = model_manifest.parent / model_run["outputs"]["best_model"]
            checkpoints[algorithm] = checkpoint
            manifest["artifacts"]["models"][algorithm] = {
                "manifest": model_manifest.relative_to(output).as_posix(),
                "checkpoint": checkpoint.relative_to(output).as_posix(),
                "seed": model_run["seed"],
                "requested_timesteps": model_run["requested_timesteps"],
                "actual_timesteps": model_run["actual_timesteps"],
            }
    return checkpoints


def _evaluate_models(
    dataset: Path, configs: Mapping[str, Path], checkpoints: Mapping[str, Path | None], output: Path
) -> tuple[dict[str, str], str | None]:
    results = evaluate_strategies(
        dataset, configs["environment"], {**checkpoints, "baseline": None},
        baseline_config=configs["baseline"],
    )
    directory = output / "evaluation"
    comparison = None
    if len(checkpoints) == 2:
        comparison = write_comparison(results, directory).relative_to(output).as_posix()
    else:
        for strategy, result in results.items():
            write_evaluation(result, directory / strategy)
    reports = {
        strategy: (directory / strategy / "evaluation_config.json").relative_to(output).as_posix()
        for strategy in results
    }
    return reports, comparison


def run_experiment(
    data_config: str | Path,
    environment_config: str | Path,
    baseline_config: str | Path,
    output_dir: str | Path,
    *,
    agent_configs: Mapping[str, str | Path],
    seed: int | None = None,
    total_timesteps: int | None = None,
    tensorboard: bool = False,
) -> Path:
    """Run one or both agents and the baseline, returning the completed run manifest."""
    if not agent_configs or agent_configs.keys() - {"ppo", "sac"}:
        raise ValueError("agent_configs must specify ppo, sac or both")
    if seed is not None:
        require_integer("seed", seed, 0, 2**32 - 1)
    if total_timesteps is not None:
        require_integer("total_timesteps", total_timesteps, 1)

    algorithms = tuple(name for name in ("ppo", "sac") if name in agent_configs)
    inputs = {name: Path(path).resolve() for name, path in {
        "data": data_config, "environment": environment_config, "baseline": baseline_config,
        **{name: agent_configs[name] for name in algorithms},
    }.items()}
    output = Path(output_dir).resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise ValueError(f"Output directory already exists: {output}; choose a new experiment directory") from error

    run_manifest = output / "run_config.json"
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "algorithms": list(algorithms),
        "seed_override": seed,
        "timesteps_override": total_timesteps,
        "tensorboard": tensorboard,
        "selection_split": "validation",
        "evaluation_split": "test",
        "configs": {},
        "stages": {},
        "artifacts": {"prepared_dataset": None, "models": {}, "evaluation": {}, "comparison": None},
    }
    with _stage(run_manifest, manifest, "configuration"):
        configs = _snapshot_configs(output, inputs, manifest)
        baseline = BaselineConfig.from_yaml(configs["baseline"])
    with _stage(run_manifest, manifest, "prepare_data"):
        dataset, source = _prepare_data(configs["data"], inputs["data"].parent, baseline, output)
        manifest["source"] = source
        manifest["artifacts"]["prepared_dataset"] = dataset.relative_to(output).as_posix()

    checkpoints = _train_models(
        algorithms, dataset, configs, run_manifest, manifest,
        seed=seed, total_timesteps=total_timesteps, tensorboard=tensorboard,
    )
    with _stage(run_manifest, manifest, "evaluation"):
        reports, comparison = _evaluate_models(dataset, configs, checkpoints, output)
        manifest["artifacts"].update(evaluation=reports, comparison=comparison)

    manifest["status"] = "completed"
    _save_manifest(run_manifest, manifest)
    return run_manifest
