import numpy as np
import pandas as pd
import torch

from agents.mlp_policy import MLPActorCritic
from data.fetcher import FEATURE_COLUMNS, add_technical_features, normalize_features
from envs.trading_env import TradingEnv


def test_features_environment_and_policy_contract() -> None:
    prices = 100.0 + np.arange(90, dtype=float) + np.sin(np.arange(90))
    data = add_technical_features(pd.DataFrame({"Close": prices}))
    data, normalizer = normalize_features(data)
    assert normalizer.columns == FEATURE_COLUMNS

    environment = TradingEnv(data, feature_columns=list(FEATURE_COLUMNS), initial_cash=1_000.0)
    observation, _ = environment.reset(seed=7)
    policy = MLPActorCritic(observation.size, environment.action_space.n)
    action, log_probability, value = policy.act(torch.as_tensor(observation))
    _, reward, terminated, truncated, info = environment.step(int(action.item()))

    assert observation.shape == environment.observation_space.shape
    assert log_probability.shape == value.shape == torch.Size([1])
    assert isinstance(reward, float)
    assert not terminated and not truncated
    assert info["portfolio_value"] > 0.0
    assert isinstance(policy.backbone[1], torch.nn.LayerNorm)

    regularized = MLPActorCritic(observation.size, environment.action_space.n, dropout=0.2, normalization="layer_norm")
    assert any(isinstance(layer, torch.nn.Dropout) for layer in regularized.backbone)
