"""Prepare chronologically split data and fit preprocessing on Train."""

from dataclasses import asdict
from decimal import Decimal
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler

from .collector import fetch_yahoo_daily, load_price_csv
from .features import build_features
from .pair_selector import align_pair, fit_pair
from .schemas import PreparedDataset, PreparedSplit, SPLITS


def split_by_time(dates: pd.DatetimeIndex, ratios: dict) -> pd.Series:
    if (
        set(ratios) != set(SPLITS)
        or any(type(ratios[name]) not in (int, float) or not 0 < ratios[name] < 1 for name in SPLITS)
        or not math.isclose(sum(ratios.values()), 1.0, rel_tol=0, abs_tol=1e-9)
    ):
        raise ValueError("split 必須包含 train、validation、test，正比例總和需為 1")
    if dates.hasnans or not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError("切分前日期必須有效且嚴格遞增")
    count = len(dates)
    train_ratio = Decimal(str(ratios["train"]))
    validation_ratio = Decimal(str(ratios["validation"]))
    train_end = int(count * train_ratio)
    validation_end = int(count * (train_ratio + validation_ratio))
    if min(train_end, validation_end - train_end, count - validation_end) < 2:
        raise ValueError("資料量不足，Train、Validation、Test 各需至少 2 個共同交易日")
    labels = np.repeat(SPLITS, (train_end, validation_end - train_end, count - validation_end))
    return pd.Series(labels, index=dates, name="split")


def _windows(features: dict, key: str, default: tuple[int, ...], minimum: int) -> tuple[int, ...]:
    values = features.get(key, default)
    if (
        not isinstance(values, (list, tuple))
        or not values
        or any(type(value) is not int or value < minimum for value in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError(f"{key} 必須是非空列表，且只包含不重複、至少為 {minimum} 的整數")
    return tuple(sorted(values))


def prepare_dataset(
    prices: pd.DataFrame,
    symbol_a: str,
    symbol_b: str,
    ratios: dict,
    features: dict,
) -> PreparedDataset:
    zscore_windows = _windows(features, "zscore_windows", (40, 60, 120), 2)
    momentum_windows = _windows(features, "momentum_windows", (3, 5, 10), 1)
    warmup = max(max(zscore_windows) - 1, max(momentum_windows))
    aligned = align_pair(prices, symbol_a, symbol_b)
    split = split_by_time(aligned.index, ratios)
    train = aligned.loc[split.eq("train")]
    if len(train) - warmup < 2:
        raise ValueError(f"Train 資料量不足：暖機需 {warmup} 筆，暖機後至少需保留 2 筆")
    pair = fit_pair(train, symbol_a, symbol_b)
    frame = build_features(
        aligned, pair, zscore_windows=zscore_windows, momentum_windows=momentum_windows
    ).iloc[warmup:]
    split = split.loc[frame.index]
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("暖機後仍有 NaN 或無限值，請檢查行情與特徵設定")
    scaler_train = frame.loc[split.eq("train")]
    scaler = StandardScaler().fit(scaler_train)
    metadata = {
        "schema_version": 1,
        "pair": {**asdict(pair), "pair_id": pair.pair_id},
        "spread_unit": "log_price_residual",
        "warmup_rows": warmup,
        "features": {"zscore_windows": zscore_windows, "momentum_windows": momentum_windows},
        "split_ratios": dict(ratios),
        "scaler": {
            "fit_start": scaler_train.index[0].date().isoformat(),
            "fit_end": scaler_train.index[-1].date().isoformat(),
            "n_observations": len(scaler_train),
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
        },
    }
    return PreparedDataset(
        dates=frame.index.to_numpy(dtype="datetime64[D]"),
        raw_spread=frame["spread"].to_numpy(copy=True),
        obs_matrix=scaler.transform(frame),
        obs_columns=tuple(frame.columns),
        split=split.to_numpy(dtype=str),
        metadata=metadata,
    )


def save_dataset(dataset: PreparedDataset, path: Path) -> None:
    """Write an NPZ with primitive arrays and JSON metadata, without replacing a file."""
    if path.suffix.lower() != ".npz":
        raise ValueError("輸出檔須使用 .npz 副檔名")
    buffer = BytesIO()
    np.savez_compressed(
        buffer,
        dates=dataset.dates,
        raw_spread=dataset.raw_spread,
        obs_matrix=dataset.obs_matrix,
        obs_columns=np.asarray(dataset.obs_columns),
        split=dataset.split,
        metadata=np.asarray(json.dumps(dataset.metadata, ensure_ascii=False, allow_nan=False)),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("xb")
    try:
        with stream:
            stream.write(buffer.getbuffer())
    except OSError:
        path.unlink(missing_ok=True)
        raise



def load_dataset(path: str | Path) -> PreparedDataset:
    """Load and validate the existing Phase 2 multi-split NPZ format."""
    with np.load(path, allow_pickle=False) as archive:
        fields = ("dates", "raw_spread", "obs_matrix", "obs_columns", "split", "metadata")
        missing = set(fields) - set(archive.files)
        if missing:
            raise ValueError(f"PreparedDataset NPZ missing fields: {', '.join(sorted(missing))}")
        columns = archive["obs_columns"]
        dates = archive["dates"]
        split = archive["split"]
        spread = archive["raw_spread"]
        features = archive["obs_matrix"]
        if columns.ndim != 1 or columns.dtype.kind != "U":
            raise ValueError("obs_columns must be a one-dimensional array of strings")
        if dates.ndim != 1 or dates.dtype.kind != "M" or split.ndim != 1 or split.dtype.kind != "U":
            raise ValueError("Invalid dates or split array in PreparedDataset NPZ")
        if spread.dtype.kind not in "fiu" or features.dtype.kind not in "fiu":
            raise ValueError("raw_spread and obs_matrix must contain real numbers")
        metadata = json.loads(archive["metadata"].item())
        if not isinstance(metadata, dict) or metadata.get("schema_version") != 1:
            raise ValueError("PreparedDataset metadata must declare schema_version 1")
    return PreparedDataset(dates, spread, features, tuple(columns.tolist()), split, metadata)


def select_split(dataset: PreparedDataset, split: str) -> PreparedSplit:
    """Extract one split without re-fitting or modifying its prepared features."""
    if split not in SPLITS:
        raise ValueError("split must be one of train, validation, test")
    mask = dataset.split == split
    return PreparedSplit(
        dates=dataset.dates[mask],
        raw_spread=dataset.raw_spread[mask],
        obs_matrix=dataset.obs_matrix[mask],
        obs_columns=dataset.obs_columns,
        split=split,
    )


def prepare_from_config(
    config_path: str | Path, *, source_directory: Path | None = None
) -> tuple[PreparedDataset, dict]:
    """Prepare data from YAML and return the resolved source for provenance."""
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError("資料設定必須為 YAML mapping")
    source = _section(config, "source")
    pair = _section(config, "pair")
    ratios = _section(config, "split")
    features = _section(config, "features")
    symbols = (_text(pair, "symbol_a"), _text(pair, "symbol_b"))
    if symbols[0] == symbols[1]:
        raise ValueError("配對需使用兩個不同的股票代號")

    source_type = _text(source, "type")
    provenance = {"type": source_type, "symbols": list(symbols)}
    if source_type in ("csv", "legacy_csv"):
        directory = source_directory if source_directory is not None else config_path.parent
        source_path = (directory / _text(source, "path")).resolve()
        prices = load_price_csv(source_path, legacy_symbols=symbols if source_type == "legacy_csv" else None)
        provenance["path"] = str(source_path)
    elif source_type == "yahoo":
        range_str = _text(source, "range")
        prices = pd.concat([fetch_yahoo_daily(symbol, range_str) for symbol in symbols])
        provenance["range"] = range_str
    else:
        raise ValueError("source.type 必須為 csv、legacy_csv 或 yahoo")
    return prepare_dataset(prices, *symbols, ratios, features), provenance


def _section(config: dict, name: str) -> dict:
    value = config.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"設定 {name} 必須為 YAML mapping")
    return value


def _text(section: dict, name: str) -> str:
    value = section.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"設定 {name} 必須為非空字串")
    return value.strip()
