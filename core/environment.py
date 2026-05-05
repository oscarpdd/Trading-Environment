import gymnasium as gym
import numpy as np
import json
import random
from .bank_account import BankAccount
from utils.logger import now


class TradingEnv(gym.Env):
    _NAMES = ["v1", "v2", "v3"]
    def __init__(self, dataset, config):
        self._dataset = dataset
        self._config = config
        self._companies = self._config['dataset']['companies']
        self._use_stocks = self._config['dataset']['use_stocks']
        self._num_companies = len(self._companies)
        self._num_stock_features = len(self._use_stocks)
        
        # Env Params
        self._initial_money = self._config['environment']['initial_money']
        self._min_buy_money = self._config['environment']['min_buy_money']
        self._min_train_days = self._config['environment']['min_train_days']
        self._transaction_fee = self._config['environment']['transaction_fee']
        self._penalty = self._config['environment']['bad_action_penalty']
        self._discount_rate = self._config['environment']['discount_rate']
        self._reward_gain = self._config['environment']['reward_gain']
        self._game_over_penalty = self._config['environment']['game_over_penalty']
        self._stop_revenue = self._config['environment']['stop_revenue']
        self._daily_interest = np.power(1 + self._config['environment']['rate_of_interest'], 1/365) - 1
        self._policy_config = self._config.get('policy', {})
        self._top_buy_fraction = self._policy_config.get('top_buy_fraction', 0.05)
        self._min_buy_candidates = self._policy_config.get('min_buy_candidates', 1)
        self._buy_temperature = max(self._policy_config.get('buy_temperature', 1.0), 1e-6)
        self._sell_threshold = self._policy_config.get('sell_threshold', 0.1)
        self._sell_mode = self._policy_config.get('sell_mode', 'proportional')
        
        # Observation space: stocks + inventory + balance + [UTC-0 Timestamp] (1 feature)
        num_time_features = 1
        # Action layout: [sell_signals N, buy_scores N, buy_budget 1].
        self.action_space = gym.spaces.Box(low=-1, high=1, shape=(2 * self._num_companies + 1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            low=-np.Inf, 
            high=np.Inf, 
            shape=(self._num_companies * (self._num_stock_features + 1) + 1 + num_time_features, ), 
            dtype=np.float32
        )
        
        self._wallet = BankAccount()
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            
        self.split = options.get('split', 'train') if options else 'train'
        self.steps = 0
        self._episode_reward = 0.0 # Track total accumulated reward
        self._wallet.reset_account(initial_money=self._initial_money)
        self._prev_total_value = self._initial_money # To calculate step ROI
        self._inventory = {c: [] for c in self._companies}
        self._num_inventory = {c: 0 for c in self._companies}
        self.last_execution_summary = self._empty_execution_summary()
        
        total_days = self._dataset.num_days(split=self.split)
        
        # min_train_days logic: ensure enough room for a long episode if in training
        if self.split == 'train' and total_days > self._min_train_days:
            self.initial_time = random.randint(0, total_days - self._min_train_days - 1)
        else:
            self.initial_time = 0
            
        self.final_time = total_days - 1
        self.done = False
        return self._get_obs(), {}

    def _get_obs(self):
        obs_time = self.initial_time + self.steps
        stock_state, time_features = self._dataset.get_stock_state(time=obs_time, split=self.split)
        
        assets_state = np.array([[self._num_inventory[c] for c in self._companies]], dtype=np.float32) / self._initial_money
        financial_state = np.array([[self._wallet.balance]]) / self._initial_money
        
        self._close_values = self._dataset.get_close_value(time=obs_time, split=self.split)
        
        state = np.concatenate([stock_state, assets_state, financial_state, time_features], axis=-1, dtype=np.float32)
        return state.flatten()

    def step(self, actions):
        actions = np.asarray(actions, dtype=np.float32).reshape(-1)
        sell_signals, buy_scores, buy_budget = self._parse_action(actions)
        sold_mask = np.zeros(self._num_companies, dtype=bool)
        bought_mask = np.zeros(self._num_companies, dtype=bool)
        released_cash = 0.0
        transaction_costs = 0.0
        
        # 1. Sell first. Buy decisions are applied only after this portfolio update.
        sell_indices = np.where(sell_signals > self._sell_threshold)[0]
        for idx in sell_indices:
            company = self._companies[idx]
            if self._num_inventory[company] > 0:
                if self._sell_mode == 'all':
                    sell_weight = 1.0
                else:
                    sell_weight = (sell_signals[idx] - self._sell_threshold) / (1.0 - self._sell_threshold)
                sell_weight = float(np.clip(sell_weight, 0.0, 1.0))
                prev_units = self._num_inventory[company]
                profit, num_sold, _ = self._sell_folder(company, amount=prev_units * sell_weight)
                released_cash += profit
                transaction_costs += self._close_values[company] * num_sold * self._transaction_fee
                sold_mask[idx] = num_sold > 0

        post_sell_cash = self._wallet.balance
        post_sell_positions = np.array([self._num_inventory[c] for c in self._companies], dtype=np.float32)

        # 2. Hold is implicit: assets that are neither sold nor selected for purchase are skipped.
        buy_indices, buy_weights = self._select_buy_candidates(buy_scores)
        buy_budget_fraction = float(np.clip((buy_budget + 1.0) / 2.0, 0.0, 1.0))
        buy_budget_amount = post_sell_cash * buy_budget_fraction
        if len(buy_indices) > 0 and buy_budget_amount >= self._min_buy_money:
            for weight, idx in sorted(zip(buy_weights, buy_indices), key=lambda item: buy_scores[item[1]], reverse=True):
                company = self._companies[idx]
                amount = float(weight) * buy_budget_amount
                if amount >= self._min_buy_money and self._buy_folder(company, amount):
                    bought_mask[idx] = True
                    transaction_costs += amount * self._transaction_fee

        self.steps += 1
        
        # DENSE REWARD CALCULATION (Step ROI)
        # Current total value (Cash + Market Value of Assets)
        current_total_value = sum(self._num_inventory[c] * self._close_values[c] for c in self._companies) + self._wallet.balance
        
        # Reward = % change in total portfolio value
        step_reward = (current_total_value / self._prev_total_value) - 1.0
        self._prev_total_value = current_total_value # Update for next step
        
        # Termination conditions
        current_revenue = self.revenue
        time_up = (self.initial_time + self.steps >= self.final_time)
        bankrupt = (current_revenue <= self._stop_revenue)
        
        self.done = time_up or bankrupt
        
        obs = self._get_obs()
        
        # Apply reward gain and game over penalty
        step_reward *= self._reward_gain
        if bankrupt:
            step_reward -= self._game_over_penalty
            
        self._episode_reward += step_reward
        
        info = {}
        if self.done:
            total_val = sum(self._num_inventory[c] * self._close_values[c] for c in self._companies) + self._wallet.balance
            info['episode_metrics'] = {
                'total_reward': self._episode_reward,
                'roi': (total_val / self._initial_money) - 1,
                'revenue': self.revenue # Relative gain vs benchmark
            }
        hold_mask = ~(sold_mask | bought_mask)
        self.last_execution_summary = {
            'cash_available': float(post_sell_cash),
            'capital_released': float(released_cash),
            'sold_mask': sold_mask.copy(),
            'bought_mask': bought_mask.copy(),
            'hold_mask': hold_mask.copy(),
            'positions_after_sell': post_sell_positions.copy(),
            'transaction_costs': float(transaction_costs),
            'buy_order': [self._companies[idx] for idx in sorted(buy_indices, key=lambda i: buy_scores[i], reverse=True) if bought_mask[idx]],
        }
        info['execution_summary'] = self.last_execution_summary
            
        return obs, step_reward, self.done, False, info

    def _parse_action(self, actions):
        if actions.shape[0] == self._num_companies:
            # Backward-compatible legacy action: negative sells, positive buys.
            sell_signals = np.clip(-actions, -1.0, 1.0)
            buy_scores = np.clip(actions, -1.0, 1.0)
            buy_budget = 1.0
            return sell_signals, buy_scores, buy_budget
        expected = 2 * self._num_companies + 1
        if actions.shape[0] != expected:
            raise ValueError(f"Expected action shape ({expected},), got ({actions.shape[0]},)")
        return (
            np.clip(actions[:self._num_companies], -1.0, 1.0),
            np.clip(actions[self._num_companies:2 * self._num_companies], -1.0, 1.0),
            float(np.clip(actions[-1], -1.0, 1.0)),
        )

    def _select_buy_candidates(self, buy_scores):
        positive = np.where(buy_scores > 0)[0]
        if len(positive) == 0:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float32)

        top_count = max(self._min_buy_candidates, int(np.ceil(self._num_companies * self._top_buy_fraction)))
        top_count = min(top_count, len(positive))
        ranked = positive[np.argsort(buy_scores[positive])[::-1]][:top_count]
        logits = buy_scores[ranked] / self._buy_temperature
        logits = logits - np.max(logits)
        weights = np.exp(logits)
        weights = weights / (np.sum(weights) + 1e-12)
        return ranked.astype(np.int64), weights.astype(np.float32)

    def _empty_execution_summary(self):
        mask = np.zeros(self._num_companies, dtype=bool)
        return {
            'cash_available': float(self._initial_money),
            'capital_released': 0.0,
            'sold_mask': mask.copy(),
            'bought_mask': mask.copy(),
            'hold_mask': np.ones(self._num_companies, dtype=bool),
            'positions_after_sell': np.zeros(self._num_companies, dtype=np.float32),
            'transaction_costs': 0.0,
            'buy_order': [],
        }

    def _buy_folder(self, company, amount):
        price = self._close_values[company]
        num_buy = amount / (price * (1 + self._transaction_fee))
        cost = price * num_buy * (1 + self._transaction_fee)
        if self._wallet.withdraw_money(self.steps, cost):
            self._inventory[company].append([price, num_buy, self.steps])
            self._num_inventory[company] += num_buy
            return True
        return False

    def _sell_folder(self, company, amount=None):
        if amount is None or amount >= self._num_inventory[company]: num_sold = self._num_inventory[company]
        else: num_sold = amount
        price = self._close_values[company]
        profit = price * num_sold * (1 - self._transaction_fee)
        self._wallet.deposit_money(self.steps, profit)
        folder_val = self._num_inventory[company] * price
        roi = profit / (folder_val + 1e-12) - 1
        self._num_inventory[company] -= num_sold
        if self._num_inventory[company] <= 0: self._inventory[company] = []
        return profit, num_sold, roi

    @property
    def revenue(self):
        total_val = sum(self._num_inventory[c] * self._close_values[c] for c in self._companies) + self._wallet.balance
        # Relative to initial money adjusted by inflation/interest
        initial_val = self._initial_money * pow(1 + self._daily_interest, self.steps)
        return (total_val - initial_val) / initial_val
