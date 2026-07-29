"""Shared execution and metrics layer for trained trading policies."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from agents.mlp_policy import MLPActorCritic
from data.fetcher import (
    FEATURE_COLUMNS,
    fetch_market_data,
    normalize_features,
    split_by_date,
)
from envs.trading_env import TradingEnv


ACTION_NAMES = {0: "hold", 1: "buy", 2: "sell"}


@dataclass
class RunnerResult:
    """Serializable output produced by validation or test execution."""

    split: str
    metrics: Dict[str, float]
    baseline_metrics: Dict[str, float]
    comparison: Dict[str, float]
    equity_curve: List[float]
    actions: List[int]
    rewards: List[float]
    steps: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        """Return the result as a plain dictionary for JSON/export layers."""
        return asdict(self)


class Runner:
    """Run a trained policy on a chronologically isolated data split."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        *,
        config_path: Optional[str] = None,
        model_path: Optional[str] = None,
        data: Optional[pd.DataFrame] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        if config is None and config_path is None:
            raise ValueError("config or config_path is required.")
        if config is None:
            with open(config_path, encoding="utf-8") as file:
                config = json.load(file)
        self.config = config
        self.data = data
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model_path = model_path or config["output"]["model_path"]
        self.model = self._load_model()

    def run(self, split: str) -> RunnerResult:
        """Execute deterministic policy actions and return all evaluation outputs."""
        split_data = self._prepare_split(split)
        environment = TradingEnv(
            split_data,
            feature_columns=list(FEATURE_COLUMNS),
            **self.config["environment"],
        )
        self.model.eval()
        observation, info = environment.reset()
        equity_curve = [float(info["portfolio_value"])]
        actions: List[int] = []
        rewards: List[float] = []
        steps: List[Dict[str, Any]] = []
        terminated = False
        truncated = False

        while not (terminated or truncated):
            with torch.no_grad():
                action, _, _ = self.model.act(
                    torch.as_tensor(
                        observation,
                        dtype=torch.float32,
                        device=self.device,
                    ),
                    deterministic=True,
                )
            action_value = int(action.item())
            observation, reward, terminated, truncated, info = environment.step(
                action_value
            )
            actions.append(action_value)
            rewards.append(float(reward))
            equity_curve.append(float(info["portfolio_value"]))
            steps.append(
                {
                    "step": int(info["step"]),
                    "date": str(split_data.index[info["step"]]),
                    "action": action_value,
                    "action_name": ACTION_NAMES[action_value],
                    "reward": float(reward),
                    "portfolio_value": float(info["portfolio_value"]),
                    "cash": float(info["cash"]),
                    "shares": float(info["shares"]),
                    "portfolio_return": float(info["portfolio_return"]),
                    "drawdown": float(info["drawdown"]),
                    "trade_cost": float(info["trade_cost"]),
                }
            )

        baseline_curve = self._buy_and_hold_curve(split_data, environment.initial_cash)
        metrics = financial_metrics(equity_curve)
        baseline_metrics = financial_metrics(baseline_curve)
        comparison = {
            "return_delta": metrics["total_return"]
            - baseline_metrics["total_return"],
            "sharpe_delta": metrics["sharpe_ratio"]
            - baseline_metrics["sharpe_ratio"],
            "drawdown_delta": metrics["max_drawdown"]
            - baseline_metrics["max_drawdown"],
        }
        return RunnerResult(
            split=split,
            metrics=metrics,
            baseline_metrics=baseline_metrics,
            comparison=comparison,
            equity_curve=equity_curve,
            actions=actions,
            rewards=rewards,
            steps=steps,
        )

    def _prepare_split(self, split: str) -> pd.DataFrame:
        """Fit the normalizer on train and transform the requested split."""
        data_config = self.config["data"]
        full_data = self.data
        if full_data is None:
            full_data = fetch_market_data(
                data_config["ticker"],
                data_config["start"],
                data_config["end"],
                interval=data_config.get("interval", "1d"),
            )
        train_data = split_by_date(
            full_data,
            data_config["train_start"],
            data_config["train_end"],
        )
        _, normalizer = normalize_features(train_data, FEATURE_COLUMNS)
        start_key = f"{split}_start"
        end_key = f"{split}_end"
        if start_key not in data_config or end_key not in data_config:
            raise ValueError(f"Config does not define dates for split {split!r}.")
        target = split_by_date(full_data, data_config[start_key], data_config[end_key])
        normalized, _ = normalize_features(
            target,
            FEATURE_COLUMNS,
            normalizer=normalizer,
        )
        return normalized

    def _load_model(self) -> MLPActorCritic:
        """Build the policy from checkpoint metadata and load its weights."""
        checkpoint = torch.load(
            self.model_path,
            map_location=self.device,
            weights_only=False,
        )
        model_config = self.config.get("model", {})
        model = MLPActorCritic(
            int(checkpoint["obs_dim"]),
            int(checkpoint["action_dim"]),
            checkpoint.get(
                "hidden_sizes",
                model_config.get("hidden_sizes", [128, 128]),
            ),
            checkpoint.get("activation", model_config.get("activation", "leaky_relu")),
            checkpoint.get("dropout", model_config.get("dropout", 0.0)),
            checkpoint.get(
                "normalization",
                model_config.get("normalization", "layer_norm"),
            ),
        ).to(self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        return model

    @staticmethod
    def _buy_and_hold_curve(data: pd.DataFrame, initial_cash: float) -> List[float]:
        """Return the equity curve for a simple buy-and-hold portfolio."""
        prices = data["Close"].to_numpy(dtype=np.float64)
        return (initial_cash * prices / prices[0]).tolist()


def financial_metrics(values: List[float]) -> Dict[str, float]:
    """Calculate return, annualized Sharpe, drawdown, and final equity."""
    equity = np.asarray(values, dtype=np.float64)
    returns = np.diff(equity) / np.maximum(equity[:-1], 1e-12)
    volatility = returns.std(ddof=1) if len(returns) > 1 else 0.0
    peak = np.maximum.accumulate(equity)
    return {
        "total_return": float(equity[-1] / equity[0] - 1.0),
        "sharpe_ratio": (
            float(np.sqrt(252) * returns.mean() / volatility)
            if volatility > 0
            else 0.0
        ),
        "max_drawdown": float(
            np.max((peak - equity) / np.maximum(peak, 1e-12))
        ),
        "final_value": float(equity[-1]),
        "observations": float(len(equity)),
    }