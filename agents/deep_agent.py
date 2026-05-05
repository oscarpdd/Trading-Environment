import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from .base_agent import Agent
from models.architectures import ActorCritic


class DeepAgent(Agent):
    def __init__(self, in_features, num_companies, config, encoder_config=None, learning_rate=3e-4, save_path='checkpoints/'):
        super().__init__()
        self.num_companies = num_companies
        self.config = config
        self.save_path = config.get('training', {}).get('rl', {}).get('save_path', save_path)
        
        # Instantiate the model (now located in models/architectures.py)
        # We pass the encoder_config to ensure architecture synchronization
        self.model = ActorCritic(
            in_features=in_features, 
            num_companies=num_companies,
            config=self.config,
            encoder_config=encoder_config
        )
        
        # --- OPTIMIZER CONFIG WITH SELECTIVE WEIGHT DECAY ---
        weight_decay = self.config['training']['rl']['weight_decay']
        
        params_w_decay = []
        params_no_decay = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad: continue
            # Exclude biases and Batch Normalization from decay
            if "bias" in name or "norm" in name.lower():
                params_no_decay.append(param)
            else:
                params_w_decay.append(param)
        
        optimizer_groups = [
            {'params': params_w_decay, 'weight_decay': weight_decay},
            {'params': params_no_decay, 'weight_decay': 0.0}
        ]
        
        self.optimizer = optim.Adam(optimizer_groups, lr=learning_rate)
        os.makedirs(save_path, exist_ok=True)
        
        # History Buffers for Transformer and AdaLN
        self.history_len = self.config['models']['le_world_model']['history_len']
        self.history_buffer = None # (num_envs, history_len, features)
        self.action_dim = 2 * num_companies + 1
        self.action_history = None  # (num_envs, history_len, 2*num_companies+1)

    def reset_history(self, env_idx=None):
        """Resets the history for a specific environment or all if None."""
        if env_idx is None:
            self.history_buffer = None
            self.action_history = None
        elif self.history_buffer is not None:
            # Re-initialize the specific env history to zeros or first observation
            # Note: The next get_actions will properly roll in the new observation
            self.history_buffer[env_idx] = 0.0
            self.action_history[env_idx] = 0.0

    def get_actions(self, state, is_training=True):
        self.model.eval()
        with torch.no_grad():
            state_tensor = torch.as_tensor(state, dtype=torch.float32)
            if state_tensor.dim() == 1: state_tensor = state_tensor.unsqueeze(0)
            
            num_envs = state_tensor.shape[0]
            device = state_tensor.device
            
            # Initialize buffers if first step or env count changed
            if self.history_buffer is None or self.history_buffer.shape[0] != num_envs:
                # Shape: (B, history_len, features)
                self.history_buffer = state_tensor.unsqueeze(1).repeat(1, self.history_len, 1)
                # Shape: (B, history_len, action_dim)
                self.action_history = torch.zeros(num_envs, self.history_len, self.action_dim).to(device)
            else:
                # Roll and update state history
                self.history_buffer = torch.roll(self.history_buffer, shifts=-1, dims=1)
                self.history_buffer[:, -1, :] = state_tensor
            
            # 1. Capture histories BEFORE updating with current action
            # These are the buffers used for the forward pass
            current_state_hist = self.history_buffer.clone()
            current_action_hist = self.action_history.clone()
            
            mean, value, _ = self.model(current_state_hist, current_action_hist)
            std = self._expanded_std(mean)
            
            if is_training:
                dist = torch.distributions.Normal(mean, std)
                raw_action = dist.rsample()
                log_prob = dist.log_prob(raw_action).sum(dim=-1)
                action = torch.tanh(raw_action)
            else:
                raw_action = mean
                action = torch.tanh(mean)
                log_prob = torch.zeros(action.shape[0], device=device)
            
            # 3. Update action history for the NEXT step
            self.action_history = torch.roll(self.action_history, shifts=-1, dims=1)
            self.action_history[:, -1, :] = action
                
        return (
            action.cpu().numpy(), 
            raw_action.cpu().numpy(),
            log_prob.cpu().numpy(), 
            value.cpu().numpy().flatten(), 
            current_state_hist.cpu().numpy(), 
            current_action_hist.cpu().numpy()
        )

    def _expanded_std(self, mean):
        sell_std = torch.exp(self.model.actor_logstd[0]).expand(mean.shape[0], self.num_companies)
        buy_std = torch.exp(self.model.actor_logstd[1]).expand(mean.shape[0], self.num_companies)
        budget_std = torch.exp(self.model.actor_logstd[2]).expand(mean.shape[0], 1)
        return torch.cat([sell_std, buy_std, budget_std], dim=-1)

    def compute_advantages(self, rewards, values, next_values, dones, gamma=0.99, gae_lambda=0.95):
        T = len(rewards)
        advantages = torch.zeros_like(rewards)
        last_gae = 0
        for t in reversed(range(T)):
            delta = rewards[t] + gamma * next_values[t] * (1 - dones[t]) - values[t]
            advantages[t] = last_gae = delta + gamma * gae_lambda * (1 - dones[t]) * last_gae
        returns = advantages + values
        return advantages, returns

    def save_model(self, step, name='ppo_agent'):
        path = os.path.join(self.save_path, f'{name}_{step}.pt')
        torch.save(self.model.state_dict(), path)

    def load_model(self, path):
        self.model.load_state_dict(torch.load(path))
        
    def load_pretrained_encoder(self, encoder_path):
        """Loads weights into the market encoder part of the AC model."""
        if not hasattr(self.model, 'market_encoder'):
            raise RuntimeError("Current asset-token ActorCritic does not accept legacy LeWM encoder checkpoints.")
        state_dict = torch.load(encoder_path)
        new_dict = {}
        for k, v in state_dict.items():
            if k.startswith('encoder.'):
                new_dict[k.replace('encoder.', 'market_encoder.')] = v
            else:
                new_dict[f'market_encoder.{k}'] = v
        self.model.load_state_dict(new_dict, strict=False)
        print(f"Loaded pretrained encoder from {encoder_path}")
