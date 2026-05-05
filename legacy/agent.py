import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import pickle
import random
import copy
from abc import ABC, abstractmethod
from bank_account import BankAccount
from utilities import now
from layers import FullyConnected


class Agent(ABC):
    def __init__(self, actions=None):
        self._actions = actions

    @abstractmethod
    def get_actions(self, state, is_training):
        pass


class RandomAgent(Agent):
    def __init__(self, companies):
        super().__init__()
        self._companies = companies

    def get_actions(self, state, is_training):
        num_envs = state.shape[0]
        # Random continuous actions in [-1, 1]
        actions = np.random.uniform(
            low=-1,
            high=1,
            size=(num_envs, len(self._companies))
        )
        return actions, None, None, None


class ReplayMemory:
    def __init__(self, batch_size, memory_size):
        self.batch_size = batch_size
        self.memory_size = memory_size
        self.memory = []

    def push(self, **kwargs):
        if len(self.memory) >= self.memory_size:
            self.memory.pop(0)
        self.memory.append(kwargs)

    def sample(self, batch_size=None):
        batch_size = self.batch_size if batch_size is None else batch_size
        return random.sample(self.memory, batch_size)

    def clear(self):
        self.memory = []

    def load_memory(self, load_path):
        if os.path.exists(load_path):
            with open(load_path, 'rb') as f:
                self.memory = pickle.load(f)

    def save_memory(self, save_path, step=0):
        with open(save_path, 'wb') as f:
            pickle.dump(self.memory, f)

    def __len__(self):
        return len(self.memory)


class ActorCritic(nn.Module):
    def __init__(self, 
                 in_features, 
                 num_companies,
                 actor_units=(512, 256),
                 critic_units=(512, 256)):
        super().__init__()
        
        # Actor network (Continuous)
        actor_layers = []
        last_dim = in_features
        for units in actor_units:
            actor_layers.append(FullyConnected(last_dim, units))
            last_dim = units
        self.actor_backbone = nn.Sequential(*actor_layers)
        
        # Output mean in [-1, 1]
        self.actor_mean = nn.Sequential(
            nn.Linear(last_dim, num_companies),
            nn.Tanh()
        )
        # Learnable log standard deviation
        self.actor_logstd = nn.Parameter(torch.zeros(num_companies))
        
        # Critic network
        critic_layers = []
        last_dim = in_features
        for units in critic_units:
            critic_layers.append(FullyConnected(last_dim, units))
            last_dim = units
        self.critic_backbone = nn.Sequential(*critic_layers)
        self.critic_head = nn.Linear(last_dim, 1)

    def forward(self, x):
        # x shape: (batch, features)
        # We process the global state
        actor_out = self.actor_backbone(x)
        mean = self.actor_mean(actor_out)
        std = torch.exp(self.actor_logstd)
        
        critic_out = self.critic_backbone(x)
        value = self.critic_head(critic_out)
        
        return mean, std, value


class DeepAgent(nn.Module):
    def __init__(self,
                 in_features,
                 num_companies,
                 learning_rate=3e-4,
                 save_path='models/'):
        super().__init__()
        self.num_companies = num_companies
        self.save_path = save_path
        
        # Models
        self.model = ActorCritic(
            in_features=in_features,
            num_companies=num_companies
        )
        
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate
        )
        
        os.makedirs(save_path, exist_ok=True)

    def get_actions(self, state, is_training=True):
        self.model.eval()
        with torch.no_grad():
            # state might be (batch, features) or (features,)
            state_tensor = torch.as_tensor(state, dtype=torch.float32)
            if state_tensor.dim() == 1:
                state_tensor = state_tensor.unsqueeze(0)
            
            mean, std, value = self.model(state_tensor)
            
            if is_training:
                # Normal distribution for continuous actions
                dist = torch.distributions.Normal(mean, std)
                action = dist.sample()
                log_prob = dist.log_prob(action).sum(dim=-1)
                action = torch.clamp(action, -1, 1)
            else:
                action = mean
                log_prob = torch.zeros(action.shape[0])
                
        return action.cpu().numpy(), log_prob.cpu().numpy(), value.cpu().numpy().flatten(), mean.cpu().numpy()

    def compute_advantages(self, rewards, values, next_values, dones, gamma=0.99, gae_lambda=0.95):
        # rewards: (T, num_envs)
        # values: (T, num_envs)
        # dones: (T, num_envs)
        T = len(rewards)
        advantages = torch.zeros_like(rewards)
        last_gae = 0
        for t in reversed(range(T)):
            # TD error: r + gamma * V(s') - V(s)
            delta = rewards[t] + gamma * next_values[t] * (1 - dones[t]) - values[t]
            advantages[t] = last_gae = delta + gamma * gae_lambda * (1 - dones[t]) * last_gae
        
        returns = advantages + values
        return advantages, returns

    def save_model(self, episode, name='ppo_agent'):
        path = os.path.join(self.save_path, f'{name}_{episode}.pt')
        torch.save(self.model.state_dict(), path)

    def load_model(self, path):
        self.model.load_state_dict(torch.load(path))
