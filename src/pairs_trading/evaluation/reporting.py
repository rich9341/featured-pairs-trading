"""Write evaluation artifacts without replacing prior runs."""

import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from .backtester import BacktestResult
from .metrics import compute_metrics, cumulative_pnl


_PROTOCOL_KEYS = ("dataset", "split", "spread_unit", "pnl_unit", "pair", "environment")
_ALIGNMENT_COLUMNS = ["Date", "NextDate", "SpreadBefore", "SpreadAfter", "EpisodeDone"]


def _new_directory(output: str | Path) -> Path:
    path = Path(output)
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise ValueError(f"Output directory already exists: {path}; choose a new evaluation directory") from error
    return path


def _metrics_row(result: BacktestResult) -> dict:
    config = result.config
    baseline = config["baseline"]
    return {
        "strategy": config["strategy"],
        "split": config["split"],
        "start": config["start"],
        "end": config["end"],
        "pnl_unit": config["pnl_unit"],
        "checkpoint": config["checkpoint"],
        "zscore_column": baseline["zscore_column"] if baseline else None,
        "entry_threshold": baseline["entry_threshold"] if baseline else None,
        "exit_threshold": baseline["exit_threshold"] if baseline else None,
        **compute_metrics(result.trades),
    }


def write_evaluation(result: BacktestResult, output: str | Path) -> Path:
    """Write the shared trade, metric, cumulative PnL and configuration files."""
    row = _metrics_row(result)
    curve = cumulative_pnl(result.trades)
    config = json.dumps(result.config, indent=2, ensure_ascii=False, allow_nan=False)
    path = _new_directory(output)
    pd.DataFrame([row]).to_csv(path / "metrics.csv", index=False)
    result.trades.to_csv(path / "trades.csv", index=False)
    curve.to_csv(path / "cumulative_pnl.csv", index=False)
    (path / "evaluation_config.json").write_text(config + "\n", encoding="utf-8")
    return path


def write_comparison(results: Mapping[str, BacktestResult], output: str | Path) -> Path:
    """Require identical Test inputs before writing side-by-side metrics and runs."""
    if set(results) != {"ppo", "sac", "baseline"}:
        raise ValueError("Comparison requires PPO, SAC and baseline results")
    reference = results["ppo"]
    rows = []
    for strategy in ("ppo", "sac", "baseline"):
        result = results[strategy]
        if result.config["strategy"] != strategy:
            raise ValueError(f"Result strategy does not match {strategy}")
        if not result.trades[_ALIGNMENT_COLUMNS].reset_index(drop=True).equals(
            reference.trades[_ALIGNMENT_COLUMNS].reset_index(drop=True)
        ):
            raise ValueError(f"Cannot compare {strategy}: dates, spread path or episode boundaries differ")
        if any(result.config[key] != reference.config[key] for key in _PROTOCOL_KEYS):
            raise ValueError(f"Cannot compare {strategy}: Test evaluation settings differ")
        rows.append(_metrics_row(result))
    path = _new_directory(output)
    for strategy, result in results.items():
        write_evaluation(result, path / strategy)
    report = path / "comparison.csv"
    pd.DataFrame(rows).to_csv(report, index=False)
    return report
