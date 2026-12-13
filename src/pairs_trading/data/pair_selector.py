"""Align a configured pair and estimate its statistics on Train."""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from statsmodels.tools.sm_exceptions import CollinearityWarning
from statsmodels.tsa.stattools import coint

from .schemas import OHLC_COLUMNS, PairDefinition


def align_pair(prices: pd.DataFrame, symbol_a: str, symbol_b: str) -> pd.DataFrame:
    if symbol_a == symbol_b:
        raise ValueError("配對需使用兩個不同的股票代號")
    legs = []
    for side, symbol in (("a", symbol_a), ("b", symbol_b)):
        leg = prices.loc[prices["symbol"].eq(symbol), ["date", *OHLC_COLUMNS]]
        if leg.empty:
            raise ValueError(f"找不到股票行情：{symbol}")
        legs.append(leg.set_index("date").add_prefix(f"{side}_"))
    aligned = legs[0].join(legs[1], how="inner", validate="one_to_one").sort_index()
    if aligned.empty:
        raise ValueError("配對沒有共同交易日")
    return aligned


def fit_pair(train: pd.DataFrame, symbol_a: str, symbol_b: str) -> PairDefinition:
    if len(train) < 8:
        raise ValueError("Train 至少需要 8 個共同交易日才能執行配對診斷及 OLS")
    closes = train[["a_close", "b_close"]].to_numpy(dtype=float)
    log_a, log_b = np.log(closes).T
    design = np.column_stack((np.ones(len(log_b)), log_b))
    params, _, rank, _ = np.linalg.lstsq(design, log_a, rcond=None)
    if rank < 2 or np.ptp(log_a) == 0:
        raise ValueError("Train 股價序列缺乏變動，無法估計配對")
    alpha, beta = params

    returns_a, returns_b = (closes[1:] / closes[:-1] - 1).T
    pearson = None
    if np.ptp(returns_a) > 0 and np.ptp(returns_b) > 0:
        value = pearsonr(returns_a, returns_b).statistic
        pearson = float(value) if np.isfinite(value) else None

    # Engle–Granger is undefined for a nearly perfectly collinear regression.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CollinearityWarning)
        statistic, pvalue, _ = coint(log_a, log_b, trend="c", autolag="aic")
    valid_coint = np.isfinite(statistic) and np.isfinite(pvalue)
    return PairDefinition(
        symbol_a=symbol_a,
        symbol_b=symbol_b,
        alpha=float(alpha),
        beta=float(beta),
        fit_start=train.index[0].date().isoformat(),
        fit_end=train.index[-1].date().isoformat(),
        n_observations=len(train),
        pearson_r=pearson,
        coint_statistic=float(statistic) if valid_coint else None,
        coint_pvalue=float(pvalue) if valid_coint else None,
    )
