from dataclasses import replace
from pathlib import Path

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest
from stable_baselines3.common.monitor import Monitor

from pairs_trading.data.collector import load_price_csv
from pairs_trading.data.preprocessing import load_dataset, prepare_dataset, save_dataset, select_split
from pairs_trading.data.schemas import PreparedDataset, PreparedSplit
from pairs_trading.environment.trading_env import PairsTradingEnv


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def dataset():
    return PreparedDataset(
        dates=np.arange("2024-01-01", "2024-01-09", dtype="datetime64[D]"),
        raw_spread=np.array([0.00, 0.01, 0.03, 0.06, 10.0, 10.1, 20.0, 20.2]),
        obs_matrix=np.arange(16, dtype=float).reshape(8, 2),
        obs_columns=("feature_a", "feature_b"),
        split=np.repeat(["train", "validation", "test"], [4, 2, 2]),
        metadata={"schema_version": 1},
    )


@pytest.fixture
def env(dataset):
    return PairsTradingEnv(select_split(dataset, "train"))


def test_observation_and_reset(env):
    obs, info = env.reset(seed=7)
    assert info == {}
    assert env.obs_columns == ("feature_a", "feature_b", "position")
    assert obs.shape == env.observation_space.shape == (3,)
    assert obs.dtype == np.float32
    assert env.action_space.shape == (1,)
    assert env.action_space.dtype == np.float32
    np.testing.assert_array_equal(env.action_space.low, [-1])
    np.testing.assert_array_equal(env.action_space.high, [1])
    assert env.observation_space.contains(obs)
    np.testing.assert_array_equal(obs, [0, 1, 0])
    next_obs, *_ = env.step(np.array([0.5]))
    np.testing.assert_array_equal(next_obs, [2, 3, 0.5])
    obs, _ = env.reset(seed=19)
    assert env.np_random_seed == 19
    assert env.get_logs().empty
    np.testing.assert_array_equal(obs, [0, 1, 0])


def test_reward_and_all_episode_intervals(env):
    env.reset()
    results = [env.step(np.array([action])) for action in (0.5, 0.8, -0.2)]
    logs = env.get_logs()
    assert logs["Date"].tolist() == ["2024-01-01", "2024-01-02", "2024-01-03"]
    assert logs["NextDate"].tolist() == ["2024-01-02", "2024-01-03", "2024-01-04"]
    np.testing.assert_allclose(logs["SpreadDiff"], [0.01, 0.02, 0.03])
    np.testing.assert_allclose(logs["PositionBefore"], [0, 0.5, 0.8])
    np.testing.assert_allclose(logs["PositionAfter"], [0.5, 0.8, -0.2])
    np.testing.assert_allclose(logs["GrossPnL"], [0.005, 0.016, -0.006])
    np.testing.assert_allclose(logs["TransactionCost"], [0.00005, 0.00003, 0.0001])
    np.testing.assert_allclose(logs["NetPnL"], [0.00495, 0.01597, -0.0061])
    np.testing.assert_array_equal(logs["Reward"], logs["NetPnL"])
    np.testing.assert_array_equal(logs["NetPnL"], logs["GrossPnL"] - logs["TransactionCost"])
    assert sum(result[1] for result in results) == pytest.approx(logs["NetPnL"].sum())
    assert logs["GrossPnL"].sum() - logs["TransactionCost"].sum() == pytest.approx(logs["NetPnL"].sum())
    assert [(result[2], result[3]) for result in results] == [(False, False), (False, False), (True, False)]
    assert env.observation_space.contains(results[-1][0])
    np.testing.assert_allclose(results[-1][0], [6, 7, -0.2])
    with pytest.raises(gym.error.ResetNeeded):
        env.step(np.array([0.0]))
    assert len(env.get_logs()) == 3


def test_step_before_reset(env):
    with pytest.raises(gym.error.ResetNeeded):
        env.step(np.array([0.0]))


@pytest.mark.parametrize("action", [[], [np.nan], [np.inf], [-np.inf], [[0.0]], [0, 1], 0.0, ["0"], [1j]])
def test_invalid_action_keeps_episode_state(env, action):
    env.reset()
    with pytest.raises(ValueError, match="Action"):
        env.step(action)
    assert env.get_logs().empty
    *_, info = env.step(np.array([0.0]))
    assert info["Date"] == "2024-01-01"


def test_action_clipping_and_unchanged_position(dataset):
    env = PairsTradingEnv(select_split(dataset, "train"), max_position=0.5)
    env.reset()
    for action in (2.0, 0.5, -3.0):
        env.step(np.array([action]))
    logs = env.get_logs()
    np.testing.assert_array_equal(logs["Action"], [2, 0.5, -3])
    np.testing.assert_array_equal(logs["PositionAfter"], [0.5, 0.5, -0.5])
    np.testing.assert_allclose(logs["TransactionCost"], [0.00005, 0, 0.0001])


def test_zero_cost_config(dataset, tmp_path):
    path = tmp_path / "environment.yaml"
    path.write_text("tcost_bp: 0\nmax_position: 2\n", encoding="utf-8")
    env = PairsTradingEnv.from_config(select_split(dataset, "train"), path)
    env.reset()
    *_, info = env.step(np.array([2.5]))
    assert info["PositionAfter"] == 2
    assert info["TransactionCost"] == 0
    assert info["Reward"] == info["GrossPnL"]
    default_env = PairsTradingEnv.from_config(select_split(dataset, "train"), ROOT / "configs/environment.yaml")
    assert default_env.cost_rate == pytest.approx(0.0001)


@pytest.mark.parametrize("config", [{"tcost_bp": -1}, {"tcost_bp": np.inf}, {"max_position": 0}, {"max_position": np.nan}])
def test_invalid_config(dataset, config):
    with pytest.raises(ValueError):
        PairsTradingEnv(select_split(dataset, "train"), **config)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"dates": np.array(["2024-01-01"], dtype="datetime64[D]")}, "at least two"),
        ({"dates": np.array(["2024-01-01", "NaT"], dtype="datetime64[D]")}, "datetime64"),
        ({"dates": np.array(["2024-01-02", "2024-01-01"], dtype="datetime64[D]")}, "strictly increasing"),
        ({"raw_spread": np.array([0.0])}, "raw_spread"),
        ({"raw_spread": np.array([0.0, np.inf])}, "raw_spread"),
        ({"obs_matrix": np.array([[np.nan, 1.0], [2.0, 3.0]])}, "obs_matrix"),
        ({"obs_matrix": np.ones((1, 2))}, "obs_matrix"),
        ({"obs_columns": ("feature_a",)}, "obs_matrix"),
        ({"obs_columns": ("feature_a", "position")}, "obs_columns"),
        ({"split": "train,test"}, "split"),
    ],
)
def test_invalid_market_input(dataset, changes, message):
    with pytest.raises(ValueError, match=message):
        replace(select_split(dataset, "test"), **changes)


def test_one_episode_per_split(dataset):
    with pytest.raises(TypeError, match="PreparedSplit"):
        PairsTradingEnv(dataset)
    with pytest.raises(ValueError, match="split"):
        select_split(dataset, "all")
    for name, days, differences in [
        ("train", ("2024-01-01", "2024-01-04"), [0.01, 0.02, 0.03]),
        ("validation", ("2024-01-05", "2024-01-06"), [0.1]),
        ("test", ("2024-01-07", "2024-01-08"), [0.2]),
    ]:
        env = PairsTradingEnv(select_split(dataset, name), tcost_bp=0)
        env.reset()
        for i, difference in enumerate(differences):
            _, reward, terminated, truncated, _ = env.step(np.ones(1))
            assert reward == pytest.approx(difference)
            assert terminated == (i == len(differences) - 1)
            assert not truncated
        logs = env.get_logs()
        assert (logs["Date"].iloc[0], logs["NextDate"].iloc[-1]) == days


def test_phase2_npz_round_trip(tmp_path):
    prices = load_price_csv(ROOT / "examples/sample_pair.csv")
    dataset = prepare_dataset(
        prices,
        "1219.TW",
        "1626.TW",
        {"train": 0.70, "validation": 0.15, "test": 0.15},
        {"zscore_windows": [3, 5], "momentum_windows": [1, 3]},
    )
    path = tmp_path / "prepared.npz"
    save_dataset(dataset, path)
    restored = load_dataset(path)
    test_split = select_split(restored, "test")
    assert isinstance(test_split, PreparedSplit)
    assert test_split.obs_columns == dataset.obs_columns
    np.testing.assert_array_equal(test_split.raw_spread, dataset.raw_spread[dataset.split == "test"])
    env = PairsTradingEnv.from_config(test_split, ROOT / "configs/environment.yaml")
    obs, _ = env.reset()
    np.testing.assert_array_equal(obs[:-1], test_split.obs_matrix[0].astype(np.float32))


def test_missing_npz_field(tmp_path):
    path = tmp_path / "incorrect.npz"
    np.savez(path, dates=np.array([], dtype="datetime64[D]"))
    with pytest.raises(ValueError, match="missing fields"):
        load_dataset(path)


def test_check_env(env):
    check_env(env)


def test_sb3_monitor(env):
    wrapped = Monitor(env)
    wrapped.reset(seed=42)
    for _ in range(3):
        _, _, terminated, truncated, info = wrapped.step(np.array([0.5], dtype=np.float32))
    assert terminated and not truncated
    assert info["episode"]["l"] == 3
    assert info["episode"]["r"] == pytest.approx(env.get_logs()["Reward"].sum(), abs=1e-6)
    works, _ = wrapped.reset(seed=43)
    assert wrapped.observation_space.contains(works)
    assert env.get_logs().empty
