"""A fixed-threshold policy over the original rolling spread Z-score."""

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from pairs_trading.data.schemas import PreparedSplit


@dataclass(frozen=True)
class BaselineConfig:
    zscore_column: str
    entry_threshold: float
    exit_threshold: float

    def __post_init__(self) -> None:
        if not isinstance(self.zscore_column, str) or not re.fullmatch(r"z[1-9][0-9]*", self.zscore_column):
            raise ValueError("zscore_column must identify a rolling Z-score column, such as z40")
        thresholds = (self.entry_threshold, self.exit_threshold)
        if (
            any(type(x) not in (int, float) or not math.isfinite(x) for x in thresholds)
            or not 0 <= self.exit_threshold < self.entry_threshold
        ):
            raise ValueError("Baseline thresholds must satisfy 0 <= exit_threshold < entry_threshold")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "BaselineConfig":
        config = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(config, dict) or set(config) != {"zscore_column", "entry_threshold", "exit_threshold"}:
            raise ValueError("Baseline YAML must define zscore_column, entry_threshold and exit_threshold")
        return cls(**config)


def restore_zscore(data: PreparedSplit, metadata: dict, column: str) -> np.ndarray:
    """Reverse the train-fitted StandardScaler for the selected feature."""
    if column not in data.obs_columns:
        raise ValueError(f"PreparedDataset does not contain Z-score column {column!r}")
    scaler = metadata.get("scaler")
    if not isinstance(scaler, dict):
        raise ValueError("Baseline requires train-fitted scaler mean and scale in PreparedDataset metadata")
    try:
        mean = np.asarray(scaler["mean"])
        scale = np.asarray(scaler["scale"])
    except (KeyError, ValueError, TypeError) as error:
        raise ValueError("Invalid scaler mean or scale in PreparedDataset metadata") from error
    expected_shape = (len(data.obs_columns),)
    if any(
        array.shape != expected_shape or array.dtype.kind not in "fiu" or not np.isfinite(array).all()
        for array in (mean, scale)
    ) or np.any(scale <= 0):
        raise ValueError("Invalid scaler metadata: finite mean and positive scale must align with obs_columns")
    index = data.obs_columns.index(column)
    with np.errstate(over="ignore", invalid="ignore"):
        zscore = data.obs_matrix[:, index] * scale[index] + mean[index]
    if not np.isfinite(zscore).all():
        raise ValueError("Restored Z-score contains non-finite values")
    return zscore


def target_position(
    zscore: float, previous: float, max_position: float, config: BaselineConfig
) -> float:
    """Enter on strict threshold crossings and exit at or inside the exit band."""
    if zscore > config.entry_threshold:
        return -max_position
    if zscore < -config.entry_threshold:
        return max_position
    if abs(zscore) <= config.exit_threshold:
        return 0.0
    return previous
