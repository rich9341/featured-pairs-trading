"""Gymnasium environment for one prepared spread episode."""

from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import yaml

from pairs_trading.data.schemas import PreparedSplit


LOG_COLUMNS = (
    "Date", "NextDate", "Action", "PositionBefore", "PositionAfter",
    "SpreadBefore", "SpreadAfter", "SpreadDiff", "GrossPnL",
    "TransactionCost", "NetPnL", "Reward",
)


class PairsTradingEnv(gym.Env[np.ndarray, np.ndarray]):
    """Apply target positions to the next spread change within one split."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        data: PreparedSplit,
        *,
        tcost_bp: float = 1.0,
        max_position: float = 1.0,
    ) -> None:
        super().__init__()
        if not isinstance(data, PreparedSplit):
            raise TypeError("data must be a PreparedSplit; select a split before creating the environment")
        if isinstance(tcost_bp, bool) or not isinstance(tcost_bp, (int, float)) or not np.isfinite(tcost_bp) or tcost_bp < 0:
            raise ValueError("tcost_bp must be finite and non-negative")
        if (
            isinstance(max_position, bool)
            or not isinstance(max_position, (int, float))
            or not 0 < max_position <= np.finfo(np.float32).max
            or np.float32(max_position) == 0
        ):
            raise ValueError("max_position must be positive and representable as float32")

        # Copy the selected arrays so mutation by callers cannot change an episode.
        self._dates = data.dates.copy()
        self._spread = data.raw_spread.astype(np.float64, copy=True)
        with np.errstate(over="ignore"):
            self._features = data.obs_matrix.astype(np.float32, copy=True)
        if not np.isfinite(self._features).all() or not np.isfinite(self._spread).all():
            raise ValueError("Spread and observation values must fit their floating-point spaces")
        self.split = data.split
        self.obs_columns = (*data.obs_columns, "position")
        self.cost_rate = tcost_bp / 10_000.0
        self.max_position = float(max_position)

        self.action_space = spaces.Box(-max_position, max_position, shape=(1,), dtype=np.float32)
        limits = np.full(len(self.obs_columns), np.inf, dtype=np.float32)
        limits[-1] = max_position
        self.observation_space = spaces.Box(-limits, limits, dtype=np.float32)
        self._index: int | None = None
        self._position = 0.0
        self._logs: list[dict[str, str | float]] = []

    @classmethod
    def from_config(cls, data: PreparedSplit, config_path: str | Path) -> "PairsTradingEnv":
        """Build an environment from YAML containing tcost_bp and max_position."""
        config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8-sig"))
        if not isinstance(config, dict) or not {"tcost_bp", "max_position"} <= config.keys():
            raise ValueError("Environment YAML must define tcost_bp and max_position")
        return cls(data, tcost_bp=config["tcost_bp"], max_position=config["max_position"])

    def _observation(self, index: int) -> np.ndarray:
        observation = np.empty(self.observation_space.shape, dtype=np.float32)
        observation[:-1] = self._features[index]
        observation[-1] = self._position
        return observation

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._index = 0
        self._position = 0.0
        self._logs.clear()
        return self._observation(0), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        index = self._index
        if index is None or index == len(self._dates) - 1:
            raise gym.error.ResetNeeded("Call reset() before stepping a new episode")

        values = np.asarray(action)
        if values.shape != (1,) or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
            raise ValueError("Action must have shape (1,) and contain a finite real number")
        target = float(np.clip(values[0], -self.max_position, self.max_position))
        requested = float(values[0])
        if not np.isfinite(requested):
            raise ValueError("Action must be representable as a finite float")
        next_index = index + 1
        before, after = float(self._spread[index]), float(self._spread[next_index])
        difference = after - before
        gross = target * difference
        cost = self.cost_rate * abs(target - self._position)
        net = gross - cost
        if not np.isfinite([difference, gross, cost, net]).all():
            raise ValueError("Spread change or PnL exceeds the supported floating-point range")

        record = {
            "Date": str(self._dates[index]),
            "NextDate": str(self._dates[next_index]),
            "Action": requested,
            "PositionBefore": self._position,
            "PositionAfter": target,
            "SpreadBefore": before,
            "SpreadAfter": after,
            "SpreadDiff": difference,
            "GrossPnL": gross,
            "TransactionCost": cost,
            "NetPnL": net,
            "Reward": net,
        }
        self._logs.append(record)
        self._index = next_index
        self._position = target
        terminated = next_index == len(self._dates) - 1
        return self._observation(next_index), net, terminated, False, record.copy()

    def get_logs(self) -> pd.DataFrame:
        """Return a snapshot of the current episode's trade records."""
        return pd.DataFrame.from_records(self._logs, columns=LOG_COLUMNS)
