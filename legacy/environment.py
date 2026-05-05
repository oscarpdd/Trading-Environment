import tqdm
from stable_baselines3.common.vec_env import SubprocVecEnv
from bank_account import BankAccount
from datasets import EnvDataset
from utilities import now
from agent import RandomAgent
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import math
import json


class TradingEnv(gym.Env):
    _NAMES = ["v1", "v2", "v3"]
    metadata = {
        "render.modes": ["human", "rgb_array"],
        "video.frames_per_second": 30
    }

    def __init__(self,
                 dataset,
                 config):
        # Configuration.
        self._dataset = dataset
        self._config = config

        # Env parameters.
        self._split = None
        self._inventory = None
        self._num_inventory = None
        self._close_values = None
        self._wallet = None
        self.initial_time, self.final_time = None, None
        self.total_reward, self.discounted_total_reward = 0, 0
        self._financial_state = None
        self._assets_state = None
        self._lstm_state = None

        # Env loaded parameters.
        self._name = self._config['environment']['name'] if self._config['environment'].get('name') is not None else 'v1'
        if self._name not in self._NAMES:
            raise ValueError(
                f'{now()} | Environment {self._name} not in available '
                f'names. Available names are: {[name for name in self._NAMES]}'
            )

        # Environment configuration.
        self._companies = self._config['dataset']['companies']
        self._use_stocks = self._config['dataset']['use_stocks']
        self._interest_rate = self._config['environment']['rate_of_interest']
        self._penalty = self._config['environment']['bad_action_penalty']
        self._reward_gain = self._config['environment']['reward_gain']
        self._game_over_penalty = self._config['environment']['game_over_penalty']
        self._stop_revenue = self._config['environment']['stop_revenue']
        self._discount_rate = self._config['environment']['discount_rate']
        self._transaction_fee = self._config['environment']['transaction_fee']
        self._initial_money = self._config['environment']['initial_money']
        self._min_buy_money = self._config['environment']['min_buy_money']
        self._daily_interest = np.power(1 + self._interest_rate, 1 / 365) - 1
        self._min_train_days = self._config['environment']['min_train_days']

        # Gym env parameters.
        super(TradingEnv, self).__init__()
        self.done = False
        self._is_success = False
        self._last_revenue = 0
        self._truncated = False
        self.steps = 0
        self.observation = None
        self.action_space = gym.spaces.Box(
            low=-1, high=1, shape=(len(self._companies),), dtype=np.float32
        )
        self.observation_space = gym.spaces.Box(
            low=-np.Inf,
            high=np.Inf,
            shape=(len(self._companies) * (len(self._use_stocks) + 1) + 2, ),
            dtype=np.float32
        )

        # Custom parameters.
        self._wallet = BankAccount()

        # # Viewer variables.
        # self._N = math.ceil(math.sqrt(len(self._companies)))
        # self._viewer, self._axes = plt.subplots(self._N, self._N, figsize=(12, 8))
        # for i in range(pow(self._N, 2)):
        #     if i >= len(self._companies):
        #         self._axes[i % self._N, i // self._N].remove()

    def _set_seed(self, seed=None):
        self.np_random = np.random.Generator(np.random.BitGenerator(seed=seed))

    def _init_inventory(self):
        self._inventory = dict()
        self._num_inventory = dict()
        for company in self._companies:
            self._inventory[company] = []
            self._num_inventory[company] = 0

    def _init_states(self):
        self._financial_state = np.zeros(
            shape=(1, 1),
            dtype=np.float32
        )
        self._assets_state = np.zeros(
            shape=(1, len(self._companies)),
            dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        if options is None:
            if self._split is None:
                self._split = 'train'
            options = {'split': self._split}
        super().reset(seed=seed, options=options)
        self.split = options['split']
        self.done = False
        self._is_success = False
        self._last_revenue = 0
        self.steps = 0
        self._wallet.reset_account(
            initial_money=self._initial_money
        )
        self._init_inventory()
        self._init_states()
        self.initial_time = 0
        self.final_time = self._dataset.num_days(split=options['split']) - 1
        self.total_reward, self.discounted_total_reward = 0, 0
        self.observation = self._get_obs()
        self._close_values = self._dataset.get_close_value(
            time=self.initial_time, split=self.split
        )
        env_info = self._get_info()
        return self.observation, env_info

    def _get_obs(self, is_reset=False):
        # Get financial state.
        self._financial_state = np.array([[self._wallet.balance]]) / self._initial_money

        # Get assets state.
        self._assets_state = np.array([[
            self._num_inventory[company]
            for company in self._companies
        ]], dtype=np.float32)

        # Normalize.
        if self._dataset.config['dataset']['normalize']:
            self._financial_state = self._financial_state.astype(np.float32) / self._initial_money
            self._assets_state = self._assets_state.astype(np.float32) / self._initial_money

        # Get stock state.
        obs_time = self.initial_time + self.steps
        stock_state, time = self._dataset.get_stock_state(
            time=obs_time,
            split=self.split
        )

        # Obtain actual close values (these are for the CURRENT step, used to execute trades).
        self._close_values = self._dataset.get_close_value(
            time=obs_time,
            split=self.split
        )

        # Concatenate all to get the environment state.
        state = np.concatenate(
            [stock_state, self._assets_state, self._financial_state],
            axis=-1,
            dtype=np.float32
        )
        return state, time

    def _get_info(self, terminal_observation=None):
        env_info = {
            'split': self._split,
            'done': self.done,
            'initial_time': self.initial_time,
            'final_time': self.final_time,
            'initial_money': self._initial_money,
            'total_reward': self.total_reward,
            'discounted_total_reward': self.discounted_total_reward,
            'step': self.steps,
            'is_success': self._is_success,
            'balance': self._wallet.balance,
            'revenue': self.revenue,
            'inventory': self._inventory,
            'num_inventory': self._num_inventory,
            'terminal_observation': terminal_observation,
            'TimeLimit.truncated': self._truncated
        }
        return env_info

    def step(self, actions):
        # Initialize step variables.
        token_actions = np.zeros(
            shape=(len(self._companies), len(self._actions)),
            dtype=np.float32
        )
        rewards = np.zeros(shape=(len(self._companies), 1), dtype=np.float32)
        num_cant_buy = 0
        num_cant_sell = 0
        num_buys = 0
        num_sells = 0

        if self.initial_time + self.steps < self.final_time - 1:
            # Process Actions:
            # action > 0.1: Buy (percentage of balance)
            # action < -0.1: Sell (percentage of inventory)
            # else: Hold
            
            buy_indices = np.where(actions > 0.1)[0]
            sell_indices = np.where(actions < -0.1)[0]
            
            # 1. Process Sells first to free up balance
            for idx in sell_indices:
                company = self._companies[idx]
                percentage = abs(actions[idx])
                # Maps abs(-0.1 to -1.0) to (0.0 to 1.0)
                sell_weight = (percentage - 0.1) / 0.9
                
                if self._num_inventory[company] > 0:
                    num_to_sell = self._num_inventory[company] * sell_weight
                    profit, sold, roi = self._sell_folder(
                        company=company,
                        amount=num_to_sell
                    )
                    rewards[idx, :] = roi
                    token_actions[idx, 2] = 1 # Represent Sell for info
                    acted[company] = True
                    num_sells += 1
            
            # 2. Process Buys
            num_buys = len(buy_indices)
            if num_buys > 0:
                # Total weight of buy actions
                buy_weights = (actions[buy_indices] - 0.1) / 0.9
                total_weight = np.sum(buy_weights)
                
                # Available balance to distribute
                current_balance = self._wallet.balance
                
                for i, idx in enumerate(buy_indices):
                    company = self._companies[idx]
                    # Individual amount based on weight relative to total buy requests
                    amount_to_spend = (buy_weights[i] / total_weight) * current_balance
                    
                    if amount_to_spend >= self._min_buy_money:
                        wasted, fee = self._buy_folder(
                            company=company,
                            amount=amount_to_spend
                        )
                        if wasted > 0:
                            token_actions[idx, 1] = 1 # Represent Buy
                            acted[company] = True
                        else:
                            rewards[idx, :] = - self._penalty
                            num_cant_buy += 1
                    else:
                        rewards[idx, :] = - self._penalty
                        num_cant_buy += 1
                    acted[company] = True

            # 3. Handle Holds (everything else)
            for idx, company in enumerate(self._companies):
                if not acted[company]:
                    # Hold logic
                    rewards[idx, :] = - self._wallet.balance * self._daily_interest + self._penalty * (self._num_inventory[company] > 0)
                    token_actions[idx, 0] = 1
                    acted[company] = True

            # If the episode is finished or the revenue is lower than a threshold
            # then add the respective rewards.
            finished_episode = self.initial_time + self.steps == self.final_time - 2
            revenue = self.revenue
            if revenue <= self._stop_revenue or finished_episode:
                profits, num_sold, rois = self._sell_all_stocks()
                revenue = self.revenue
                self.done = finished_episode if revenue > self._stop_revenue else True
                self._is_success = True if (revenue > 0 and self.done) else False
                for company in self._companies:
                    company_index = self._companies.index(company)
                    if num_sold[company] > 0:
                        rewards[company_index, :] = rois[company]
                        token_actions[company_index, :] = np.identity(
                            len(self._actions)
                        )[2]
                    if self.done:
                        if revenue < 0:
                            rewards[company_index, :] += - self._game_over_penalty
                        else:
                            rewards[company_index, :] += revenue
                        rewards[company_index, :] += self.steps / 365
            else:
                self.done = False

            # Calculate the discounted total reward and total reward and return.
            self.discounted_total_reward += np.sum(rewards) * np.power(
                self._discount_rate,
                self.steps
            ) / len(self._companies)
            self.total_reward += np.sum(rewards) / len(self._companies)

            # Update variables.
            self.steps += 1
            self.observation = self._get_obs()

            # Get next value.
            # next_output = self.agent.local_model(
            #     np.expand_dims(self.state, axis=0)
            # )

            # Summarize info from the environment (agent estimations).
            # env_info = {
            #     'value': value.numpy()[0],
            #     'next_value': next_output['V'].numpy()[0],
            #     'probabilities': probs.numpy()[0],
            # }

            # Change the value of reward using a gain (only for training purposes).
            rewards *= self._reward_gain
        env_info = self._get_info(
            terminal_observation=self.observation if self.done else None
        )
        env_info['token_actions'] = token_actions
        env_info['rewards'] = rewards
        if self._name == 'v1':
            rewards = float(np.sum(rewards))
        elif self._name == 'v2':
            rewards = self.revenue - self._last_revenue
            if num_buys > 0:
                rewards -= num_cant_buy * self._penalty / num_buys
            if num_sells > 0:
                rewards -= num_cant_sell * self._penalty / num_sells
            if self.done and self.revenue < 0:
                rewards -= self._game_over_penalty
            self._last_revenue = self.revenue
        elif self._name == 'v3':
            rewards = self.revenue - self._last_revenue
            self._last_revenue = self.revenue
        
        # Gymnasium API updates.
        terminated = self.done
        truncated = self._truncated
        return self.observation, rewards, terminated, truncated, env_info

    def _buy_folder(self, company, amount=None):
        amount = self._wallet.balance if amount is None else amount
        num_buy = amount / (self._close_values[company] * (1 + self._transaction_fee + 1e-12))
        wasted = self._close_values[company] * num_buy
        fee = wasted * self._transaction_fee
        if self._wallet.balance >= wasted + fee and num_buy > 0:
            self._wallet.withdraw_money(
                step=self.steps,
                money=wasted + fee
            )
            self._inventory[company].append(
                [self._close_values[company], num_buy, self.steps]
            )
            self._num_inventory[company] += num_buy
        else:
            wasted = 0
            fee = 0
        return wasted + fee, fee

    def _sell_folder(self, company, amount=None):
        if amount is None or amount >= self._num_inventory[company]:
            num_sold = self._num_inventory[company]
        else:
            num_sold = amount
            
        profit = self._close_values[company] * num_sold * (1 - self._transaction_fee)
        if profit > 0:
            self._wallet.deposit_money(
                step=self.steps,
                money=profit
            )
        
        # Calculate ROI based on total value of folder before sell
        folder_value = self._get_folder_value(company=company)
        roi = profit / (folder_value + 1e-12) - 1
        
        self._num_inventory[company] -= num_sold
        # Note: In a real FIFO system, we would remove specific entries from self._inventory.
        # For simplicity, if partial, we just reduce the count and keep the oldest prices.
        if amount is None or self._num_inventory[company] <= 0:
            self._inventory[company] = []
            self._num_inventory[company] = 0
            
        return profit, num_sold, roi

    def _sell_all_stocks(self):
        profits, num_sold, roi = {}, {}, {}
        for company in self._companies:
            if self._num_inventory[company] > 0:
                profits[company], num_sold[company], roi[company] = self._sell_folder(
                    company=company
                )
            else:
                profits[company] = 0
                num_sold[company] = 0
                roi[company] = 0
        return profits, num_sold, roi

    def _get_folder_value(self, company):
        return self._num_inventory[company] * self._close_values[company]

    @property
    def folders_value(self):
        folder_value = 0
        for company in self._inventory.keys():
            folder_value += self._get_folder_value(company=company)
        return folder_value

    @property
    def initial_wallet_present_value(self):
        return self._config['environment']['initial_money'] * pow(
            1 + self._daily_interest, self.steps
        )

    @property
    def revenue(self):
        total_value = self.folders_value + self.balance
        init_wallet_pv = self.initial_wallet_present_value
        revenue = (total_value - init_wallet_pv) / init_wallet_pv
        return revenue

    @property
    def balance(self):
        return self._wallet.balance

    @property
    def split(self):
        return self._split

    @split.setter
    def split(self, new_split):
        self._split = new_split

    def render(self, mode='human'):
        pass
        # unscaled_state = self.dataset.denormalize_data(
        #     self.state[0, :, :, 0:-2]
        # )
        # date_format = mpl_dates.DateFormatter('%d-%m-%Y')
        # for i in range(self.N*self.N):
        #     if i < len(self.companies):
        #         self.axes[i % self.N, i // self.N].clear()
        #         start = self.steps
        #         end = start + self.dataset.time_window_size
        #         data = {
        #             'Date': self.dataset.test_dates[start:end],
        #             'Open': unscaled_state[
        #                     i, :, self.dataset.stock_index['Open']
        #                     ],
        #             'Close': unscaled_state[
        #                      i, :, self.dataset.stock_index['Close']
        #                      ],
        #             'High': unscaled_state[
        #                     i, :, self.dataset.stock_index['High']
        #                     ],
        #             'Low': unscaled_state[
        #                    i, :, self.dataset.stock_index['Low']
        #                    ]
        #         }
        #         df = pandas.DataFrame(data)
        #         df['Date'] = pandas.to_datetime(df['Date'])
        #         df['Date'] = df['Date'].apply(mpl_dates.date2num)
        #         candlestick_ohlc(
        #             self._axes[i % self._N, i // self._N],
        #             df.values,
        #             width=0.5,
        #             colorup='green',
        #             colordown='red',
        #             alpha=1
        #         )
        #         self._axes[i % self._N, i // self._N].xaxis.set_major_formatter(
        #             date_format
        #         )
        #         self._axes[i % self._N, i // self._N].set_ylabel(
        #             self._companies[i]
        #         )
        #         self._axes[i % self._N, i // self._N].set_title(
        #             f'Num. Actions: '
        #             f'{self.agent.num_inventory[self._companies[i]]}'
        #         )
        #         self._axes[i % self._N, i // self._N].set_facecolor(
        #             (0.0, 0.0, 0.0)
        #         )
        #         self._axes[i % self._N, i // self._N].grid('on')
        # title = f'Agent Revenue: {100*self.get_revenue():3.2f}% | Acc. Reward: {self.discounted_total_reward:4.2f} | Avg. Reward per Step: {self.total_reward / (self.steps + 1):2.3f}\n'
        # title += f'Step: {self.steps}/{len(self._dataset.test_dates)} | Money in Wallet: {format_price(self.agent.get_wallet(), decimals=False)}'
        # self._viewer.suptitle(title)
        # self._viewer.patch.set_facecolor((0.4, 0.4, 0.4))
        # self._viewer.autofmt_xdate()
        # self._viewer.tight_layout()
        # self._viewer.canvas.draw()
        # self._viewer.canvas.flush_events()
        # plt.pause(0.02)

    def start_rendering(self):
        plt.ion()

    def close(self):
        super().close()
        # self.render()
        # filename = os.path.join(self.save_path, 'trading_environment_test.png')
        # self.viewer.savefig(filename)


if __name__ == '__main__':
    cpth = r'C:\Users\Oscar\Desktop\PyCharmProjects\TradeAgent\financial_state_encoder\reinforcement_config.json'
    with open(cpth, 'r') as file:
        cfg = json.load(file)
    num_envs = 8
    agent = RandomAgent(
        companies=cfg['dataset']['companies'],
        actions=cfg['environment']['actions']
    )
    # env = TradingEnv(
    #     config_path=config_path
    # )
    ds = EnvDataset(config_path=cpth)
    env = SubprocVecEnv(env_fns=[
        lambda: TradingEnv(
            dataset=ds,
            config=ds.config
        )
    ] * num_envs, start_method='spawn')

    episodes = 10000

    total_rewards = []
    discounted_total_rewards = []
    final_balance = []
    steps = []
    revenues = []
    pbar = tqdm.trange(episodes)
    real_episode = 0

    env.env_method('reset', seed=0, options=dict(split='train'))
    state = env.reset()
    done = [False] * num_envs
    while real_episode < episodes:
        action, _, _ = agent.get_actions(state=state, is_training=True)
        state, rew, done, info = env.step(actions=action)
        real_episode += sum(done)
        for i, d in enumerate(done):
            if d:
                total_rewards.append(info[i]['total_reward'])
                discounted_total_rewards.append(
                    info[i]['discounted_total_reward'])
                final_balance.append(info[i]['balance'])
                steps.append(info[i]['step'])
                revenues.append(info[i]['revenue'])
                pbar.update()
                pbar.set_description(
                    f'Number of episodes: {real_episode}'
                )
    n_bins = 100
    fig, axs = plt.subplots(5, 1)
    axs[0].hist(final_balance, bins=n_bins)
    axs[0].set_title('Balance')
    axs[1].hist(total_rewards, bins=n_bins)
    axs[1].set_title('Total Reward')
    axs[2].hist(discounted_total_rewards, bins=n_bins)
    axs[2].set_title('Discounted Total Reward')
    axs[3].hist(steps, bins=n_bins)
    axs[3].set_title('Total Steps')
    axs[4].hist(revenues, bins=n_bins)
    axs[4].set_title('Revenue')
    plt.show()
