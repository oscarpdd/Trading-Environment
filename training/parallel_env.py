"""Parallel Gymnasium environment management for trading rollouts."""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional, Tuple

import gymnasium as gym
import numpy as np
import pandas as pd

from data.fetcher import FEATURE_COLUMNS
from envs.trading_env import TradingEnv


class ParallelTradingEnvs:
    """Run synchronized trading environments through Gymnasium vector APIs."""

    def __init__(
        self,
        data: pd.DataFrame,
        environment_config: Dict[str, Any],
        num_envs: int = 1,
        backend: Literal["sync", "async"] = "sync",
    ) -> None:
        if num_envs <= 0:
            raise ValueError("num_envs must be positive.")
        if backend not in {"sync", "async"}:
            raise ValueError("backend must be 'sync' or 'async'.")
        self.num_envs = int(num_envs)
        self.backend = backend
        factories = [
            self._make_factory(data, environment_config)
            for _ in range(self.num_envs)
        ]
        if backend == "async":
            self.vector_env = gym.vector.AsyncVectorEnv(
                factories,
                shared_memory=False,
            )
        else:
            self.vector_env = gym.vector.SyncVectorEnv(factories)

    @staticmethod
    def _make_factory(data: pd.DataFrame, config: Dict[str, Any]):
        """Create a picklable environment factory for sync or async workers."""
        frame = data.copy()
        environment_config = dict(config)

        def factory() -> TradingEnv:
            return TradingEnv(
                frame.copy(),
                feature_columns=[
                    "return_1d",
                    "sma_20",
                    "sma_50",
                    "rsi_14",
                    "volatility_20",
                ],
                **environment_config,
            )

        return factory

    @property
    def observation_space(self):
        """Expose the vector observation space."""
        return self.vector_env.single_observation_space

    @property
    def action_space(self):
        """Expose the vector action space."""
        return self.vector_env.single_action_space

    def reset(
        self,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset all environments and return batched observations."""
        return self.vector_env.reset(seed=seed)

    def step(self, actions: np.ndarray):
        """Advance all environments with one discrete action per worker."""
        return self.vector_env.step(np.asarray(actions, dtype=np.int64))

    def close(self) -> None:
        """Close worker processes and release environment resources."""
        self.vector_env.close()