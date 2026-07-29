"""Modular PPO trainer for parallel trading environments."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as functional

from agents.mlp_policy import MLPActorCritic
from data.fetcher import FEATURE_COLUMNS
from envs.trading_env import TradingEnv
from training.live_plot import LiveTrainingPlotter
from training.parallel_env import ParallelTradingEnvs
from training.replay_memory import ReplayMemory, RolloutBatch
from utils.logger import get_logger


class PPOTrainer:
    """Collect parallel rollouts and optimize an actor-critic with PPO."""

    def __init__(
        self,
        config: Dict[str, Any],
        train_data,
        validation_data=None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.config = config
        self.training_config = config["training"]
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.logger = get_logger(
            "ppo_trainer",
            log_dir=config["output"].get("log_dir", "runs/training"),
        )
        self.environment_config = config["environment"]
        self.num_envs = int(self.training_config.get("num_envs", 1))
        self.rollout_steps = int(self.training_config["rollout_steps"])
        self.parallel_envs = ParallelTradingEnvs(
            train_data,
            self.environment_config,
            num_envs=self.num_envs,
            backend=self.training_config.get("parallel_backend", "sync"),
        )
        self.validation_data = validation_data
        self.validation_env = (
            TradingEnv(
                validation_data,
                feature_columns=list(FEATURE_COLUMNS),
                **self.environment_config,
            )
            if validation_data is not None
            else None
        )
        model_config = config["model"]
        self.model = MLPActorCritic(
            self.parallel_envs.observation_space.shape[0],
            self.parallel_envs.action_space.n,
            tuple(model_config["hidden_sizes"]),
            model_config.get("activation", "leaky_relu"),
            model_config.get("dropout", 0.0),
            model_config.get("normalization", "layer_norm"),
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=float(self.training_config["learning_rate"]),
        )
        self.best_score = -float("inf")
        plot_config = config["output"].get("live_plot", {})
        self.live_plotter = LiveTrainingPlotter(
            enabled=plot_config.get("enabled", False),
            refresh_seconds=plot_config.get("refresh_seconds", 0.25),
            output_path=plot_config.get(
                "output_path",
                "runs/training/live_training.png",
            ),
        )

    def train(self) -> Path:
        """Run PPO updates until the configured transition budget is reached."""
        total_timesteps = int(self.training_config["total_timesteps"])
        seed = int(self.training_config.get("seed", 42))
        observations, _ = self.parallel_envs.reset(seed=seed)
        completed = 0
        update_index = 0
        self.logger.info(
            "training_start device=%s envs=%d backend=%s total_timesteps=%d",
            self.device,
            self.num_envs,
            self.parallel_envs.backend,
            total_timesteps,
        )

        try:
            while completed < total_timesteps:
                rollout, observations = self._collect_rollout(observations)
                completed += self.rollout_steps * self.num_envs
                update_index += 1
                losses = self._update(rollout)
                validation_metrics = self._validate()
                score = validation_metrics.get(
                    "total_return",
                    float(rollout.rewards.mean().detach().cpu()),
                )
                action_counts = np.bincount(
                    rollout.actions.detach().cpu().numpy(), minlength=3
                )
                self.logger.info(
                    "update=%d steps=%d reward_mean=%.6f loss=%.6f "
                    "policy=%.6f value=%.6f entropy=%.6f "
                    "actions=(hold:%d,buy:%d,sell:%d) val_return=%.6f "
                    "val_drawdown=%.6f",
                    update_index,
                    completed,
                    float(rollout.rewards.mean().detach().cpu()),
                    losses["loss"],
                    losses["policy_loss"],
                    losses["value_loss"],
                    losses["entropy"],
                    int(action_counts[0]),
                    int(action_counts[1]),
                    int(action_counts[2]),
                    validation_metrics.get("total_return", 0.0),
                    validation_metrics.get("max_drawdown", 0.0),
                )
                if score > self.best_score:
                    self.best_score = score
                    path = self._save_checkpoint()
                    self.logger.info(
                        "checkpoint_saved path=%s score=%.6f",
                        path,
                        score,
                    )
                self.live_plotter.publish(
                    {
                        "steps": completed,
                        "reward_mean": float(rollout.rewards.mean().detach().cpu()),
                        "loss": losses["loss"],
                        "validation_return": validation_metrics.get(
                            "total_return", 0.0
                        ),
                        "actions_hold": int(action_counts[0]),
                        "actions_buy": int(action_counts[1]),
                        "actions_sell": int(action_counts[2]),
                    }
                )
        finally:
            self.parallel_envs.close()

        self.logger.info("training_finished best_score=%.6f", self.best_score)
        return Path(self.config["output"]["model_path"])

    def _collect_rollout(
        self,
        observations: np.ndarray,
    ) -> Tuple[RolloutBatch, np.ndarray]:
        """Collect one fixed-length batch from every parallel environment."""
        memory = ReplayMemory(
            self.rollout_steps,
            self.num_envs,
            self.parallel_envs.observation_space.shape,
        )
        self.model.eval()
        for _ in range(self.rollout_steps):
            observation_tensor = torch.as_tensor(
                observations,
                dtype=torch.float32,
                device=self.device,
            )
            with torch.no_grad():
                actions, log_probs, values = self.model.act(observation_tensor)
            next_observations, rewards, terminated, truncated, _ = (
                self.parallel_envs.step(actions.cpu().numpy())
            )
            dones = np.logical_or(terminated, truncated).astype(np.float32)
            memory.add(
                observations,
                actions.cpu().numpy(),
                log_probs.cpu().numpy(),
                rewards,
                dones,
                values.cpu().numpy(),
            )
            observations = next_observations

        with torch.no_grad():
            _, next_values = self.model(
                torch.as_tensor(
                    observations,
                    dtype=torch.float32,
                    device=self.device,
                )
            )
        advantages, returns = memory.compute_returns_and_advantages(
            next_values,
            float(self.training_config["gamma"]),
            float(self.training_config["gae_lambda"]),
        )
        batch = memory.as_batch(advantages, returns, self.device)
        batch.advantages = (
            batch.advantages - batch.advantages.mean()
        ) / (batch.advantages.std(unbiased=False) + 1e-8)
        return batch, observations

    def _update(self, batch: RolloutBatch) -> Dict[str, float]:
        """Run clipped PPO minibatch updates over one rollout."""
        settings = self.training_config
        sample_count = len(batch.actions)
        batch_size = min(int(settings["batch_size"]), sample_count)
        indexes = np.arange(sample_count)
        losses = {"loss": [], "policy_loss": [], "value_loss": [], "entropy": []}
        self.model.train()
        for _ in range(int(settings["epochs"])):
            np.random.shuffle(indexes)
            for start in range(0, sample_count, batch_size):
                minibatch = torch.as_tensor(
                    indexes[start : start + batch_size], device=self.device
                )
                log_probs, entropy, values = self.model.evaluate_actions(
                    batch.observations[minibatch], batch.actions[minibatch]
                )
                ratio = (log_probs - batch.old_log_probs[minibatch]).exp()
                clip = float(settings["clip_ratio"])
                policy_loss = -torch.minimum(
                    ratio * batch.advantages[minibatch],
                    torch.clamp(ratio, 1.0 - clip, 1.0 + clip)
                    * batch.advantages[minibatch],
                ).mean()
                value_loss = functional.mse_loss(
                    values, batch.returns[minibatch]
                )
                loss = (
                    policy_loss
                    + float(settings["value_coefficient"]) * value_loss
                    - float(settings["entropy_coefficient"]) * entropy.mean()
                )
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.optimizer.step()
                losses["loss"].append(float(loss.detach().cpu()))
                losses["policy_loss"].append(float(policy_loss.detach().cpu()))
                losses["value_loss"].append(float(value_loss.detach().cpu()))
                losses["entropy"].append(float(entropy.mean().detach().cpu()))
        return {key: float(np.mean(values)) for key, values in losses.items()}

    def _validate(self) -> Dict[str, float]:
        """Evaluate deterministically on the validation environment."""
        if self.validation_env is None:
            return {}
        self.model.eval()
        observation, info = self.validation_env.reset()
        values = [float(info["portfolio_value"])]
        done = False
        while not done:
            with torch.no_grad():
                action, _, _ = self.model.act(
                    torch.as_tensor(
                        observation,
                        dtype=torch.float32,
                        device=self.device,
                    ),
                    deterministic=True,
                )
            observation, _, terminated, truncated, info = self.validation_env.step(
                int(action.item())
            )
            values.append(float(info["portfolio_value"]))
            done = terminated or truncated
        equity = np.asarray(values, dtype=np.float64)
        peak = np.maximum.accumulate(equity)
        return {
            "total_return": float(equity[-1] / equity[0] - 1.0),
            "max_drawdown": float(
                np.max((peak - equity) / np.maximum(peak, 1e-12))
            ),
        }

    def _save_checkpoint(self) -> Path:
        """Persist model metadata required for later validation/evaluation."""
        path = Path(self.config["output"]["model_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "obs_dim": self.model.obs_dim,
                "action_dim": self.model.action_dim,
                "hidden_sizes": self.config["model"]["hidden_sizes"],
                "activation": self.model.activation_name,
                "dropout": self.model.dropout_rate,
                "normalization": self.model.normalization,
                "feature_columns": list(FEATURE_COLUMNS),
            },
            path,
        )
        return path