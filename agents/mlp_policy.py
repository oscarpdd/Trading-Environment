"""PyTorch MLP actor-critic policy for discrete trading actions."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch.distributions import Categorical


class MLPActorCritic(nn.Module):
    """Shared MLP torso with categorical actor and scalar critic heads."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: Sequence[int] = (128, 128),
        activation: Union[str, type[nn.Module]] = "leaky_relu",
        dropout: float = 0.0,
        normalization: Optional[str] = "layer_norm",
    ) -> None:
        """Initialize the actor-critic network.

        ``LayerNorm`` is the default because PPO receives correlated,
        non-stationary observations and may use small minibatches. ``BatchNorm``
        remains available for experiments, while ``None`` disables normalization.
        """
        super().__init__()
        if obs_dim <= 0:
            raise ValueError("obs_dim must be positive.")
        if action_dim <= 1:
            raise ValueError("action_dim must be greater than one.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the interval [0, 1).")
        if normalization not in {None, "layer_norm", "batch_norm"}:
            raise ValueError("normalization must be 'layer_norm', 'batch_norm', or None.")

        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.dropout_rate = float(dropout)
        self.normalization = normalization
        self.activation_name = self._activation_name(activation)
        self.backbone = self._build_mlp(
            obs_dim, hidden_sizes, activation, dropout, normalization
        )
        last_dim = hidden_sizes[-1] if hidden_sizes else obs_dim
        self.actor = nn.Linear(last_dim, action_dim)
        self.critic = nn.Linear(last_dim, 1)

        self.apply(self._init_weights)
        nn.init.xavier_uniform_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return action logits and state-value estimates."""
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        features = self.backbone(obs.float())
        logits = self.actor(features)
        value = self.critic(features).squeeze(-1)
        return logits, value

    def distribution(self, obs: torch.Tensor) -> Categorical:
        """Build a categorical action distribution from observations."""
        logits, _ = self.forward(obs)
        return Categorical(logits=logits)

    def act(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample or select actions and return action, log-probability, value."""
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return log-probabilities, entropy, and values for PPO-style updates."""
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        log_prob = dist.log_prob(actions.long())
        entropy = dist.entropy()
        return log_prob, entropy, value

    @staticmethod
    def _build_mlp(
        input_dim: int,
        hidden_sizes: Sequence[int],
        activation: Union[str, type[nn.Module]],
        dropout: float,
        normalization: Optional[str],
    ) -> nn.Sequential:
        layers: list[nn.Module] = []
        previous_dim = input_dim
        if isinstance(activation, str):
            activation_name = activation.lower().replace("-", "_")
            activation_factory = {
                "leaky_relu": lambda: nn.LeakyReLU(negative_slope=0.01),
                "relu": nn.ReLU,
                "tanh": nn.Tanh,
            }.get(activation_name)
            if activation_factory is None:
                raise ValueError(f"Unsupported activation: {activation}")
        else:
            activation_factory = activation

        for hidden_dim in hidden_sizes:
            if hidden_dim <= 0:
                raise ValueError("Hidden layer sizes must be positive.")
            layers.append(nn.Linear(previous_dim, hidden_dim))
            if normalization == "layer_norm":
                layers.append(nn.LayerNorm(hidden_dim))
            elif normalization == "batch_norm":
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(activation_factory())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            previous_dim = hidden_dim
        return nn.Sequential(*layers)

    @staticmethod
    def _activation_name(activation: Union[str, type[nn.Module]]) -> str:
        if isinstance(activation, str):
            name = activation.lower().replace("-", "_")
            if name not in {"leaky_relu", "relu", "tanh"}:
                raise ValueError(f"Unsupported activation: {activation}")
            return name
        return activation.__name__.lower()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            if self.activation_name in {"leaky_relu", "relu"}:
                slope = 0.01 if self.activation_name == "leaky_relu" else 0.0
                nn.init.kaiming_uniform_(
                    module.weight, a=slope, nonlinearity="leaky_relu"
                )
            else:
                nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)