"""Causal features computed from aligned prices and a fixed hedge ratio."""

import numpy as np
import pandas as pd

from .schemas import PairDefinition


def build_features(
    prices: pd.DataFrame,
    pair: PairDefinition,
    *,
    zscore_windows: tuple[int, ...],
    momentum_windows: tuple[int, ...],
) -> pd.DataFrame:
    spread = np.log(prices["a_close"]) - (pair.alpha + pair.beta * np.log(prices["b_close"]))
    columns = {"spread": spread, "spread_diff": spread.diff()}
    for window in zscore_windows:
        history = spread.rolling(window, min_periods=window)
        mean = history.mean()
        std = history.std(ddof=1)
        flat = std.le(1e-12)
        columns[f"z{window}"] = ((spread - mean) / std.mask(flat)).mask(flat, 0.0)
        for side in ("a", "b"):
            columns[f"{side}_high_max_{window}"] = prices[f"{side}_high"].rolling(window).max()
            columns[f"{side}_low_min_{window}"] = prices[f"{side}_low"].rolling(window).min()
            columns[f"{side}_close_ma_{window}"] = prices[f"{side}_close"].rolling(window).mean()

    for window in momentum_windows:
        for side in ("a", "b"):
            columns[f"{side}_momentum_{window}"] = prices[f"{side}_close"].pct_change(window, fill_method=None)
    return pd.DataFrame(columns, index=prices.index)
