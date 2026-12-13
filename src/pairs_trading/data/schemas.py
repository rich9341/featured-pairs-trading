"""Contracts for daily prices and prepared observations."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


PRICE_COLUMNS = ("date", "symbol", "open", "high", "low", "close", "volume")
OHLC_COLUMNS = ("open", "high", "low", "close")
SPLITS = ("train", "validation", "test")


def validate_prices(frame: pd.DataFrame, *, allow_missing_volume: bool = False) -> pd.DataFrame:
    """Return normalized prices sorted by date and symbol."""
    if frame.columns.has_duplicates:
        raise ValueError("行情欄位名稱不可重複")
    missing = sorted(set(PRICE_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"行情缺少必要欄位：{', '.join(missing)}")
    if frame.empty:
        raise ValueError("行情資料沒有任何資料列")

    prices = frame.loc[:, list(PRICE_COLUMNS)].copy()
    dates = prices["date"].astype("string")
    if not dates.str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False).all():
        raise ValueError("date 必須為 YYYY-MM-DD 格式")
    prices["date"] = pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce")
    if prices["date"].isna().any():
        raise ValueError("date 含無效日期")
    prices["symbol"] = prices["symbol"].astype("string").str.strip()
    if prices["symbol"].fillna("").eq("").any():
        raise ValueError("symbol 不可空白")
    if prices.duplicated(["symbol", "date"]).any():
        raise ValueError("同一股票同一交易日有重複資料（symbol、date）")

    for column in OHLC_COLUMNS:
        values = pd.to_numeric(prices[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        if not (np.isfinite(values) & (values > 0)).all():
            raise ValueError(f"{column} 必須是有限的正數價格")
        prices[column] = values

    if allow_missing_volume and prices["volume"].isna().all():
        prices["volume"] = np.nan
    else:
        volume = pd.to_numeric(prices["volume"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        if not (np.isfinite(volume) & (volume >= 0)).all():
            raise ValueError("volume 必須是有限的非負數")
        prices["volume"] = volume

    return prices.sort_values(["date", "symbol"], ignore_index=True)


@dataclass(frozen=True)
class PairDefinition:
    symbol_a: str
    symbol_b: str
    alpha: float
    beta: float
    fit_start: str
    fit_end: str
    n_observations: int
    pearson_r: float | None
    coint_statistic: float | None
    coint_pvalue: float | None

    @property
    def pair_id(self) -> str:
        return f"{self.symbol_a}/{self.symbol_b}"


@dataclass(frozen=True)
class PreparedDataset:
    """Aligned dates, raw spread, standardized features and split labels."""

    dates: np.ndarray
    raw_spread: np.ndarray
    obs_matrix: np.ndarray
    obs_columns: tuple[str, ...]
    split: np.ndarray
    metadata: dict

    def __post_init__(self) -> None:
        count = len(self.dates)
        if self.dates.shape != (count,) or np.isnat(self.dates).any():
            raise ValueError("PreparedDataset 日期必須是有效的一維時間序列")
        if np.any(self.dates[1:] <= self.dates[:-1]):
            raise ValueError("PreparedDataset 日期必須嚴格遞增")
        if self.raw_spread.shape != (count,) or not np.isfinite(self.raw_spread).all():
            raise ValueError("PreparedDataset raw_spread 必須與日期對齊且為有限值")
        if not self.obs_columns or len(set(self.obs_columns)) != len(self.obs_columns):
            raise ValueError("PreparedDataset 特徵欄位必須唯一且非空")
        if self.obs_matrix.shape != (count, len(self.obs_columns)) or not np.isfinite(self.obs_matrix).all():
            raise ValueError("PreparedDataset 特徵矩陣的形狀或數值無效")
        if self.split.shape != (count,) or tuple(dict.fromkeys(self.split)) != SPLITS:
            raise ValueError("PreparedDataset 必須包含 Train、Validation、Test 三個區段")
        for name in SPLITS:
            positions = np.flatnonzero(self.split == name)
            if len(positions) < 2 or positions[-1] - positions[0] + 1 != len(positions):
                raise ValueError(f"{name} 必須是至少包含 2 筆資料的連續區段")



@dataclass(frozen=True)
class PreparedSplit:
    """Validated market inputs for exactly one contiguous episode."""

    dates: np.ndarray
    raw_spread: np.ndarray
    obs_matrix: np.ndarray
    obs_columns: tuple[str, ...]
    split: str

    def __post_init__(self) -> None:
        if not isinstance(self.split, str) or self.split not in SPLITS:
            raise ValueError("split must be one of train, validation, test")
        dates, spread, features = map(np.asarray, (self.dates, self.raw_spread, self.obs_matrix))
        if dates.ndim != 1 or dates.dtype.kind != "M" or np.isnat(dates).any():
            raise ValueError("dates must be a one-dimensional array of valid datetime64 values")
        if len(dates) < 2 or np.any(dates[1:] <= dates[:-1]):
            raise ValueError("dates must contain at least two strictly increasing observations")
        if spread.shape != dates.shape or spread.dtype.kind not in "fiu" or not np.isfinite(spread).all():
            raise ValueError("raw_spread must contain one finite real value per date")
        columns = tuple(self.obs_columns)
        if (
            not columns
            or any(not isinstance(name, str) or not name or name == "position" for name in columns)
            or len(set(columns)) != len(columns)
        ):
            raise ValueError("obs_columns must be unique, non-empty names; position is reserved")
        if (
            features.shape != (len(dates), len(columns))
            or features.dtype.kind not in "fiu"
            or not np.isfinite(features).all()
        ):
            raise ValueError("obs_matrix must contain finite real values aligned with dates and obs_columns")
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "raw_spread", spread)
        object.__setattr__(self, "obs_matrix", features)
        object.__setattr__(self, "obs_columns", columns)
