import json
import os
from pathlib import Path
import subprocess
import sys
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr
from statsmodels.tsa.stattools import coint

from pairs_trading.data import collector
from pairs_trading.data.features import build_features
from pairs_trading.data.pair_selector import align_pair
from pairs_trading.data.preprocessing import prepare_dataset, split_by_time
from pairs_trading.data.schemas import PairDefinition, validate_prices


ROOT = Path(__file__).resolve().parents[1]
SYMBOLS = ("1219.TW", "1626.TW")
RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
WINDOWS = {"zscore_windows": [3, 5], "momentum_windows": [1, 3]}


@pytest.fixture
def prices():
    return collector.load_price_csv(ROOT / "examples/sample_pair.csv")


def test_time_split_and_input_order(prices):
    dates = pd.date_range("2024-01-01", periods=100)
    split = split_by_time(dates, RATIOS)
    assert split.value_counts().to_dict() == {"train": 70, "validation": 15, "test": 15}
    data = prepare_dataset(prices.sample(frac=1, random_state=7), *SYMBOLS, RATIOS, WINDOWS)
    assert np.all(data.dates[1:] > data.dates[:-1])
    assert list(dict.fromkeys(data.split)) == ["train", "validation", "test"]
    assert [np.count_nonzero(data.split == name) for name in RATIOS] == [29, 7, 8]
    assert data.dates[0] == np.datetime64("2024-01-05")
    assert data.metadata["pair"]["fit_start"] == "2024-01-01"
    assert data.metadata["scaler"]["fit_start"] == "2024-01-05"


def test_pair_diagnostics_use_train(prices):
    dataset = prepare_dataset(prices, *SYMBOLS, RATIOS, WINDOWS)
    train = align_pair(prices, *SYMBOLS).iloc[:33]
    a, b = train["a_close"], train["b_close"]
    stat, pvalue, _ = coint(np.log(a), np.log(b), trend="c", autolag="aic")
    expected_beta, expected_alpha = np.polyfit(np.log(b), np.log(a), deg=1)
    pair = dataset.metadata["pair"]
    assert pair["alpha"] == pytest.approx(expected_alpha)
    assert pair["beta"] == pytest.approx(expected_beta)
    assert pair["pearson_r"] == pytest.approx(pearsonr(a.pct_change().dropna(), b.pct_change().dropna()).statistic)
    assert pair["coint_statistic"] == pytest.approx(stat)
    assert pair["coint_pvalue"] == pytest.approx(pvalue)
    np.testing.assert_allclose(
        dataset.raw_spread[:29], (np.log(a) - (expected_alpha + expected_beta * np.log(b))).iloc[4:]
    )


def test_test_prices_cannot_change_training_or_validation(prices):
    original = prepare_dataset(prices, *SYMBOLS, RATIOS, WINDOWS)
    future = prices.copy()
    mask = future["date"].eq(future["date"].max()) & future["symbol"].eq(SYMBOLS[0])
    future.loc[mask, ["open", "high", "low", "close"]] *= 1.5
    changed = prepare_dataset(
        future, *SYMBOLS, RATIOS, {"zscore_windows": [5, 3], "momentum_windows": [3, 1]}
    )
    assert changed.metadata["pair"] == original.metadata["pair"]
    assert changed.metadata["scaler"] == original.metadata["scaler"]
    assert changed.obs_columns == original.obs_columns
    np.testing.assert_array_equal(changed.dates, original.dates)
    np.testing.assert_array_equal(changed.split, original.split)
    np.testing.assert_array_equal(changed.obs_matrix[:-1], original.obs_matrix[:-1])
    np.testing.assert_array_equal(changed.raw_spread[:-1], original.raw_spread[:-1])
    assert changed.raw_spread[-1] != original.raw_spread[-1]
    assert not np.array_equal(changed.obs_matrix[-1], original.obs_matrix[-1])
    np.testing.assert_allclose(original.obs_matrix[original.split == "train"].mean(axis=0), 0, atol=1e-10)


def test_feature_formulas_and_warmup():
    prices = pd.DataFrame(
        {"a_close": np.exp([0, 1, 2, 3]), "b_close": [1, 1, 1, 1],
         "a_high": [2, 4, 9, 21], "a_low": [0.5, 2, 6, 20],
         "b_high": [2, 2, 2, 2], "b_low": [0.5, 0.5, 0.5, 0.5]}
    )
    pair = PairDefinition("A", "B", 0, 1, "2024-01-01", "2024-01-04", 4, None, None, None)
    features = build_features(prices, pair, zscore_windows=(3,), momentum_windows=(2,))
    assert features["z3"].iloc[:2].isna().all()
    assert features["a_momentum_2"].iloc[:2].isna().all()
    assert features.loc[2, "spread"] == pytest.approx(2)
    assert features.loc[2, "spread_diff"] == pytest.approx(1)
    assert features.loc[2, "z3"] == pytest.approx(1)
    assert features.loc[2, "a_high_max_3"] == 9
    assert features.loc[2, "a_low_min_3"] == 0.5
    assert features.loc[2, "a_close_ma_3"] == pytest.approx(prices["a_close"].iloc[:3].mean())
    assert features.loc[2, "a_momentum_2"] == pytest.approx(np.exp(2) - 1)
    prices["a_close"] = 1
    flat = build_features(prices, pair, zscore_windows=(3,), momentum_windows=(2,))
    assert flat["z3"].iloc[:2].isna().all()
    assert flat["z3"].iloc[2:].eq(0).all()


@pytest.mark.parametrize("invalid", ["0", "-10", "inf", "NaN", ""])
def test_invalid_csv_price(tmp_path, invalid):
    path = tmp_path / "prices.csv"
    path.write_text(
        f"date,symbol,open,high,low,close,volume\n2024-01-01,0012,1,2,1,{invalid},100\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="close.*正數"):
        collector.load_price_csv(path)


def test_missing_csv_column(tmp_path):
    path = tmp_path / "prices.csv"
    path.write_text("date,symbol\n2024-01-01,0012\n", encoding="utf-8")
    with pytest.raises(ValueError, match="缺少必要欄位.*close"):
        collector.load_price_csv(path)


@pytest.mark.parametrize(
    ("contents", "error"),
    [
        ("", "缺少欄位標題"),
        ("date,date\n", "名稱不可重複"),
        ("date,symbol\n2024-01-01,0012,extra\n", "欄位數與標題不符"),
    ],
)
def test_malformed_csv(tmp_path, contents, error):
    path = tmp_path / "prices.csv"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        collector.load_price_csv(path)


def test_reject_duplicate_dates(prices):
    duplicate = pd.concat([prices, prices.iloc[[0]]])
    with pytest.raises(ValueError, match="重複資料"):
        validate_prices(duplicate)


def test_reject_insufficient_data(prices):
    with pytest.raises(ValueError, match="資料量不足"):
        prepare_dataset(prices.iloc[:10], *SYMBOLS, RATIOS, WINDOWS)
    with pytest.raises(ValueError, match="暖機"):
        prepare_dataset(prices, *SYMBOLS, RATIOS, {"zscore_windows": [120]})


def test_legacy_csv_uses_only_ohlc(tmp_path):
    path = tmp_path / "legacy.csv"
    path.write_text(
        "date,0012_open,0012_high,0012_low,0012,0034_open,0034_high,0034_low,0034,spread,z40\n"
        "2024-01-01,1,2,1,1,4,5,3,4,not-used,not-used\n",
        encoding="utf-8",
    )
    prices = collector.load_price_csv(path, legacy_symbols=("0012", "0034"))
    assert prices["symbol"].tolist() == ["0012", "0034"]
    assert prices["close"].tolist() == [1, 4]
    assert prices["volume"].isna().all()
    assert "z40" not in prices


def test_yahoo_daily_normalizes_quotes(monkeypatch):
    payload = {"chart": {"result": [{
        "meta": {"exchangeTimezoneName": "Asia/Taipei"},
        "timestamp": [1704063600],
        "indicators": {"quote": [{"open": [1], "high": [2], "low": [1], "close": [2], "volume": [30]}]},
    }]}}

    def response(request, timeout):
        assert "interval=1d&range=1y" in request.full_url
        assert timeout > 0
        return BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr(collector, "urlopen", response)
    prices = collector.fetch_yahoo_daily("1219.TW", "1y")
    assert prices.loc[0, "date"] == pd.Timestamp("2024-01-01")
    assert prices.loc[0, "volume"] == 30


def test_prepare_data_cli(tmp_path):
    target = tmp_path / "out" / "prepared.npz"
    command = [
        sys.executable, str(ROOT / "scripts/prepare_data.py"),
        "--config", str(ROOT / "examples/sample_pair.yaml"), "--output", str(target),
    ]
    options = {
        "cwd": tmp_path, "capture_output": True, "encoding": "utf-8",
        "env": {**os.environ, "PYTHONIOENCODING": "utf-8"},
    }
    result = subprocess.run(command, **options)
    assert result.returncode == 0, result.stderr
    assert "44" in result.stdout
    with np.load(target, allow_pickle=False) as data:
        assert data["obs_matrix"].shape == (44, 20)
        assert data["raw_spread"].shape == data["dates"].shape == data["split"].shape
        assert len(data["obs_columns"]) == data["obs_matrix"].shape[1]
        assert json.loads(data["metadata"].item())["spread_unit"] == "log_price_residual"
    original = target.read_bytes()
    result = subprocess.run(command, **options)
    assert result.returncode == 2
    assert "輸出檔已存在" in result.stderr
    assert target.read_bytes() == original
