"""Summary statistics in log-spread PnL units."""

import numpy as np
import pandas as pd


PNL_UNIT = "log_spread_pnl"


def cumulative_pnl(trades: pd.DataFrame) -> pd.DataFrame:
    """Start at zero and credit each step's net PnL on its NextDate."""
    if trades.empty:
        raise ValueError("Cannot summarize an empty trade log")
    net = trades["NetPnL"].to_numpy(dtype=float)
    if not np.isfinite(net).all():
        raise ValueError("NetPnL must be finite")
    dates = [trades["Date"].iloc[0], *trades["NextDate"]]
    cumulative = np.concatenate(([0.0], np.cumsum(net)))
    return pd.DataFrame({
        "Date": dates,
        "CumulativeSpreadPnL": cumulative,
        "DrawdownSpreadPnL": np.maximum.accumulate(cumulative) - cumulative,
    })


def compute_metrics(trades: pd.DataFrame) -> dict[str, float | int]:
    """Compute unannualized episode metrics from the shared trade log."""
    curve = cumulative_pnl(trades)
    net = trades["NetPnL"].to_numpy(dtype=float)
    turnover = (trades["PositionAfter"] - trades["PositionBefore"]).abs()
    mean = float(net.mean())
    standard_deviation = float(net.std(ddof=1)) if len(net) > 1 else float("nan")
    return {
        "total_spread_pnl": float(curve["CumulativeSpreadPnL"].iloc[-1]),
        "mean_step_spread_pnl": mean,
        "step_spread_pnl_std": standard_deviation,
        "spread_pnl_sharpe_like_unannualized": mean / standard_deviation if standard_deviation > 0 else float("nan"),
        "max_drawdown_spread_pnl": float(curve["DrawdownSpreadPnL"].max()),
        "win_rate": float(np.mean(net > 0)),
        "total_turnover": float(turnover.sum()),
        "position_changes": int((turnover > 0).sum()),
        "total_transaction_cost_spread_pnl": float(trades["TransactionCost"].sum()),
        "episode_length": len(trades),
    }
