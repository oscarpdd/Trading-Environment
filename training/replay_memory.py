"""On-policy rollout storage used by PPO."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch


@dataclass
class RolloutBatch:
    """Flattened rollout tensors ready for PPO minibatch updates."""

    observations: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    rewards: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor


class ReplayMemory:
    """Fixed-size on-policy memory for parallel environment transitions."""

    def __init__(
        self,
        capacity: int,
        num_envs: int,
        observation_shape: Tuple[int, ...],
    ) -> None:
        if capacity <= 0 or num_envs <= 0:
            raise ValueError("capacity and num_envs must be positive.")
        self.capacity = int(capacity)
        self.num_envs = int(num_envs)
        self.observations = np.zeros(
            (capacity, num_envs, *observation_shape), dtype=np.float32
        )
        self.actions = np.zeros((capacity, num_envs), dtype=np.int64)
        self.log_probs = np.zeros((capacity, num_envs), dtype=np.float32)
        self.rewards = np.zeros((capacity, num_envs), dtype=np.float32)
        self.dones = np.zeros((capacity, num_envs), dtype=np.float32)
        self.values = np.zeros((capacity, num_envs), dtype=np.float32)
        self.position = 0

    def add(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        values: np.ndarray,
    ) -> None:
        """Append one synchronized transition for every environment."""
        if self.position >= self.capacity:
            raise RuntimeError("ReplayMemory is full; call reset before reusing it.")
        index = self.position
        self.observations[index] = observations
        self.actions[index] = actions
        self.log_probs[index] = log_probs
        self.rewards[index] = rewards
        self.dones[index] = dones
        self.values[index] = values
        self.position += 1

    def compute_returns_and_advantages(
        self,
        next_values: torch.Tensor,
        gamma: float,
        gae_lambda: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute GAE returns while masking episode boundaries."""
        if self.position != self.capacity:
            raise RuntimeError("Cannot compute advantages before memory is full.")
        rewards = torch.as_tensor(self.rewards)
        dones = torch.as_tensor(self.dones)
        values = torch.as_tensor(self.values)
        advantages = torch.zeros_like(rewards)
        gae = torch.zeros(self.num_envs)
        next_value = next_values.detach().cpu()

        for index in reversed(range(self.capacity)):
            mask = 1.0 - dones[index]
            delta = rewards[index] + gamma * next_value * mask - values[index]
            gae = delta + gamma * gae_lambda * mask * gae
            advantages[index] = gae
            next_value = values[index]
        return advantages, advantages + values

    def as_batch(
        self,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        device: torch.device,
    ) -> RolloutBatch:
        """Flatten time and environment dimensions into PPO samples."""
        if self.position != self.capacity:
            raise RuntimeError("Cannot flatten an incomplete rollout.")
        observations = torch.as_tensor(self.observations).flatten(0, 1)
        actions = torch.as_tensor(self.actions).flatten()
        old_log_probs = torch.as_tensor(self.log_probs).flatten()
        return RolloutBatch(
            observations=observations.to(device),
            actions=actions.to(device),
            old_log_probs=old_log_probs.to(device),
            rewards=torch.as_tensor(self.rewards).flatten().to(device),
            returns=returns.flatten().to(device),
            advantages=advantages.flatten().to(device),
        )

    def reset(self) -> None:
        """Discard transitions after one PPO update."""
        self.position = 0