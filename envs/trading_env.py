"""Gymnasium trading environment for single-asset reinforcement learning."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces


class TradingEnv(gym.Env):
    """Single-asset long-only trading environment.

    The environment expects a time-ordered ``pandas.DataFrame`` containing a
    close-price column plus already engineered numeric features. Actions are
    discrete:

    - ``0``: hold
    - ``1``: buy with all available cash
    - ``2``: sell the full current position

    Rewards are step portfolio returns penalized by drawdown increases and,
    optionally, short-window return variance.
    """

    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(
        self,
        data: pd.DataFrame,
        *,
        initial_cash: float = 10_000.0,
        transaction_cost_pct: float = 0.001,
        slippage_pct: float = 0.0005,
        drawdown_penalty: float = 0.1,
        variance_penalty: float = 0.0,
        variance_window: int = 20,
        price_column: str = "Close",
        feature_columns: Optional[List[str]] = None,
        render_mode: Optional[str] = None,
    ) -> None:
        """Create a trading environment.

        Args:
            data: Time-indexed market data with price and feature columns.
            initial_cash: Starting cash balance.
            transaction_cost_pct: Proportional fee paid on each trade.
            slippage_pct: Adverse execution slippage applied to trade prices.
            drawdown_penalty: Penalty multiplier for new drawdown.
            variance_penalty: Penalty multiplier for rolling return variance.
            variance_window: Number of recent returns used for variance penalty.
            price_column: Column used for execution and mark-to-market pricing.
            feature_columns: Numeric feature columns used in observations. If
                omitted, all numeric columns except ``price_column`` are used.
            render_mode: Gymnasium render mode. Currently supports ``"human"``.
        """
        super().__init__()

        if price_column not in data.columns:
            raise ValueError(f"Missing required price column: {price_column}")
        if len(data) < 2:
            raise ValueError("TradingEnv requires at least two rows of data.")
        if initial_cash <= 0:
            raise ValueError("initial_cash must be positive.")
        if transaction_cost_pct < 0 or slippage_pct < 0:
            raise ValueError("Transaction costs and slippage must be non-negative.")

        self.data = data.copy().reset_index(drop=True)
        self.price_column = price_column
        self.initial_cash = float(initial_cash)
        self.transaction_cost_pct = float(transaction_cost_pct)
        self.slippage_pct = float(slippage_pct)
        self.drawdown_penalty = float(drawdown_penalty)
        self.variance_penalty = float(variance_penalty)
        self.variance_window = max(int(variance_window), 2)
        self.render_mode = render_mode

        self.feature_columns = feature_columns or self._infer_feature_columns()
        if not self.feature_columns:
            raise ValueError("At least one numeric feature column is required.")

        self.features = self.data[self.feature_columns].astype(np.float32).to_numpy()
        self.prices = self.data[self.price_column].astype(np.float32).to_numpy()
        if not np.all(np.isfinite(self.features)):
            raise ValueError("Feature columns contain NaN or infinite values.")
        if not np.all(np.isfinite(self.prices)) or np.any(self.prices <= 0):
            raise ValueError("Prices must be finite and strictly positive.")

        account_features = 3
        obs_dim = self.features.shape[1] + account_features
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(3)

        self.current_step = 0
        self.cash = self.initial_cash
        self.shares = 0.0
        self.portfolio_value = self.initial_cash
        self.peak_portfolio_value = self.initial_cash
        self.returns: List[float] = []
        self.trades: List[Dict[str, float]] = []

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset account state and return the first observation."""
        super().reset(seed=seed)
        del options

        self.current_step = 0
        self.cash = self.initial_cash
        self.shares = 0.0
        self.portfolio_value = self.initial_cash
        self.peak_portfolio_value = self.initial_cash
        self.returns = []
        self.trades = []

        return self._get_obs(), self._get_info()

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Apply an action and advance the simulation one bar."""
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action}; expected 0, 1, or 2.")

        price = float(self.prices[self.current_step])
        previous_value = self._portfolio_value(price)
        trade_cost = self._execute_trade(action, price)

        self.current_step += 1
        terminated = self.current_step >= len(self.prices) - 1
        truncated = False

        next_price = float(self.prices[self.current_step])
        self.portfolio_value = self._portfolio_value(next_price)
        portfolio_return = (
            self.portfolio_value - previous_value
        ) / max(previous_value, 1e-12)
        self.returns.append(float(portfolio_return))

        previous_peak = self.peak_portfolio_value
        self.peak_portfolio_value = max(self.peak_portfolio_value, self.portfolio_value)
        drawdown = self._drawdown(self.portfolio_value)
        previous_drawdown = self._drawdown(previous_value, peak=previous_peak)
        drawdown_increase = max(0.0, drawdown - previous_drawdown)

        recent_returns = self.returns[-self.variance_window :]
        variance = float(np.var(recent_returns)) if len(recent_returns) > 1 else 0.0
        reward = (
            portfolio_return
            - self.drawdown_penalty * drawdown_increase
            - self.variance_penalty * variance
        )

        info = self._get_info()
        info.update(
            {
                "action": action,
                "trade_cost": float(trade_cost),
                "portfolio_return": float(portfolio_return),
                "drawdown": float(drawdown),
                "return_variance": variance,
            }
        )

        return self._get_obs(), float(reward), terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        """Build the normalized observation vector for the current step."""
        price = float(self.prices[self.current_step])
        total_value = self._portfolio_value(price)
        max_affordable_shares = self.initial_cash / price

        account_state = np.array(
            [
                self.cash / self.initial_cash,
                self.shares / max(max_affordable_shares, 1e-12),
                total_value / self.initial_cash,
            ],
            dtype=np.float32,
        )
        return np.concatenate(
            [self.features[self.current_step], account_state], dtype=np.float32
        )

    def render(self) -> None:
        """Print the current account state when using human render mode."""
        price = float(self.prices[self.current_step])
        total_value = self._portfolio_value(price)
        print(
            f"step={self.current_step} price={price:.2f} cash={self.cash:.2f} "
            f"shares={self.shares:.6f} value={total_value:.2f}"
        )

    def _execute_trade(self, action: int, price: float) -> float:
        """Execute the requested trade and return transaction fees paid."""
        if action == 1:
            return self._buy(price)
        if action == 2:
            return self._sell(price)
        return 0.0

    def _buy(self, price: float) -> float:
        execution_price = price * (1.0 + self.slippage_pct)
        denominator = execution_price * (1.0 + self.transaction_cost_pct)
        shares_to_buy = self.cash / denominator
        if shares_to_buy <= 0:
            return 0.0

        gross_value = shares_to_buy * execution_price
        fee = gross_value * self.transaction_cost_pct
        self.cash -= gross_value + fee
        self.shares += shares_to_buy
        self.trades.append(
            {
                "step": float(self.current_step),
                "action": 1.0,
                "price": execution_price,
                "shares": shares_to_buy,
                "fee": fee,
            }
        )
        return fee

    def _sell(self, price: float) -> float:
        if self.shares <= 0:
            return 0.0

        execution_price = price * (1.0 - self.slippage_pct)
        shares_to_sell = self.shares
        gross_value = shares_to_sell * execution_price
        fee = gross_value * self.transaction_cost_pct
        self.cash += gross_value - fee
        self.shares = 0.0
        self.trades.append(
            {
                "step": float(self.current_step),
                "action": 2.0,
                "price": execution_price,
                "shares": shares_to_sell,
                "fee": fee,
            }
        )
        return fee

    def _portfolio_value(self, price: float) -> float:
        return float(self.cash + self.shares * price)

    def _drawdown(self, value: float, *, peak: Optional[float] = None) -> float:
        reference_peak = self.peak_portfolio_value if peak is None else peak
        return float(max(0.0, (reference_peak - value) / max(reference_peak, 1e-12)))

    def _get_info(self) -> Dict[str, Any]:
        price = float(self.prices[self.current_step])
        total_value = self._portfolio_value(price)
        return {
            "step": self.current_step,
            "price": price,
            "cash": float(self.cash),
            "shares": float(self.shares),
            "portfolio_value": total_value,
            "total_return": (total_value / self.initial_cash) - 1.0,
        }

    def _infer_feature_columns(self) -> List[str]:
        numeric_columns = self.data.select_dtypes(include=[np.number]).columns.tolist()
        return [column for column in numeric_columns if column != self.price_column]
