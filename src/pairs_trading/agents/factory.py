"""Build SB3 policies from Featured's YAML model parameters."""

import math
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import gymnasium as gym
from stable_baselines3 import PPO, SAC


ALGORITHMS = {"ppo": PPO, "sac": SAC}
_COMMON = {"learning_rate", "batch_size", "gamma", "ent_coef", "policy_kwargs"}
_PARAMETERS = {
    "ppo": _COMMON | {
        "n_steps", "n_epochs", "gae_lambda", "clip_range", "clip_range_vf",
        "normalize_advantage", "vf_coef", "max_grad_norm", "target_kl",
    },
    "sac": _COMMON | {
        "buffer_size", "learning_starts", "tau", "train_freq", "gradient_steps",
        "target_update_interval", "target_entropy",
    },
}
_INTEGER_MINIMUMS = {
    "batch_size": 1, "n_steps": 2, "n_epochs": 1, "buffer_size": 1,
    "learning_starts": 0, "train_freq": 1, "target_update_interval": 1,
}
_UNIT_INTERVAL = {"gamma", "gae_lambda", "tau"}
_POSITIVE = {"learning_rate", "clip_range", "clip_range_vf", "max_grad_norm", "target_kl"}
_OPTIONAL = {"clip_range_vf", "target_kl"}


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def require_integer(name: str, value: Any, minimum: int, maximum: int | None = None) -> int:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        bounds = f"between {minimum} and {maximum}" if maximum is not None else f">= {minimum}"
        raise ValueError(f"{name} must be an integer {bounds}")
    return value


def _validate_architecture(algorithm: str, value: Any) -> None:
    if not isinstance(value, Mapping) or set(value) - {"net_arch"}:
        raise ValueError("model.policy_kwargs must be a mapping supporting net_arch")
    layers = value.get("net_arch", [])
    keys = {"pi", "vf"} if algorithm == "ppo" else {"pi", "qf"}
    if isinstance(layers, Mapping):
        if set(layers) != keys:
            raise ValueError(f"model.policy_kwargs.net_arch must contain {', '.join(sorted(keys))}")
        networks = layers.values()
    else:
        networks = [layers]
    for network in networks:
        if not isinstance(network, list) or any(type(width) is not int or width <= 0 for width in network):
            raise ValueError("model.policy_kwargs.net_arch must use lists of positive integer widths")


def _validate_entropy(algorithm: str, value: Any) -> None:
    if _is_number(value) and value >= 0:
        return
    if algorithm == "sac" and isinstance(value, str):
        if value == "auto":
            return
        if value.startswith("auto_"):
            try:
                initial = float(value.removeprefix("auto_"))
            except ValueError:
                initial = 0.0
            if math.isfinite(initial) and initial > 0:
                return
    raise ValueError(f"model.ent_coef is invalid for {algorithm.upper()}")


def create_model(
    algorithm: str,
    env: gym.Env,
    model_params: Mapping[str, Any],
    *,
    seed: int = 0,
) -> PPO | SAC:
    """Construct an MLP policy with validated algorithm-specific parameters."""
    if not isinstance(algorithm, str) or algorithm not in ALGORITHMS:
        raise ValueError("algorithm must be 'ppo' or 'sac'")
    require_integer("seed", seed, 0, 2**32 - 1)
    if not isinstance(model_params, Mapping):
        raise ValueError("model must be a YAML mapping")
    unknown = model_params.keys() - _PARAMETERS[algorithm]
    if unknown:
        raise ValueError(f"Unsupported {algorithm.upper()} model parameter(s): {', '.join(sorted(map(str, unknown)))}")

    for key, value in model_params.items():
        name = f"model.{key}"
        if key in _INTEGER_MINIMUMS:
            require_integer(name, value, _INTEGER_MINIMUMS[key])
        elif key in _UNIT_INTERVAL:
            if not _is_number(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and between 0 and 1")
        elif key in _POSITIVE:
            if value is None and key in _OPTIONAL:
                continue
            if not _is_number(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        elif key == "policy_kwargs":
            _validate_architecture(algorithm, value)
        elif key == "ent_coef":
            _validate_entropy(algorithm, value)
        elif key == "vf_coef":
            if not _is_number(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        elif key == "normalize_advantage":
            if type(value) is not bool:
                raise ValueError(f"{name} must be a boolean")
        elif key == "gradient_steps":
            if type(value) is not int or (value != -1 and value < 1):
                raise ValueError(f"{name} must be -1 or a positive integer")
        elif key == "target_entropy":
            if value != "auto" and not _is_number(value):
                raise ValueError(f"{name} must be 'auto' or a finite number")

    if algorithm == "ppo" and model_params.get("normalize_advantage", True):
        require_integer("model.batch_size with normalize_advantage", model_params.get("batch_size", 64), 2)

    try:
        return ALGORITHMS[algorithm](
            "MlpPolicy", env, seed=seed, device="cpu", **deepcopy(dict(model_params))
        )
    except (AssertionError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid {algorithm.upper()} model configuration: {error}") from error
