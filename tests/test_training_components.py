import numpy as np
import pandas as pd
import torch

from data.fetcher import add_technical_features, normalize_features
from training.parallel_env import ParallelTradingEnvs
from training.replay_memory import ReplayMemory


def make_data():
    prices = 100.0 + np.arange(90, dtype=float) + np.sin(np.arange(90))
    data = add_technical_features(pd.DataFrame({"Close": prices}))
    return normalize_features(data)[0]


def test_replay_memory_flattens_parallel_rollout():
    memory = ReplayMemory(capacity=2, num_envs=2, observation_shape=(3,))
    for _ in range(2):
        memory.add(
            np.ones((2, 3), dtype=np.float32),
            np.zeros(2, dtype=np.int64),
            np.zeros(2, dtype=np.float32),
            np.ones(2, dtype=np.float32),
            np.zeros(2, dtype=np.float32),
            np.zeros(2, dtype=np.float32),
        )
    advantages, returns = memory.compute_returns_and_advantages(
        torch.zeros(2), gamma=0.99, gae_lambda=0.95
    )
    batch = memory.as_batch(advantages, returns, torch.device("cpu"))

    assert batch.observations.shape == (4, 3)
    assert batch.actions.shape == (4,)
    assert batch.rewards.shape == (4,)


def test_parallel_trading_envs_step_in_batches():
    envs = ParallelTradingEnvs(
        make_data(),
        {"initial_cash": 1_000.0},
        num_envs=2,
        backend="sync",
    )
    try:
        observations, _ = envs.reset(seed=3)
        next_observations, rewards, terminated, truncated, _ = envs.step(
            np.array([0, 1])
        )
        assert observations.shape == (2, 8)
        assert next_observations.shape == (2, 8)
        assert rewards.shape == (2,)
        assert terminated.shape == (2,)
        assert truncated.shape == (2,)
    finally:
        envs.close()