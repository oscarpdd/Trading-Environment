import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json
import os
import tqdm
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, TensorDataset
from core.environment import TradingEnv
from core.datasets import EnvDataset
from agents.deep_agent import DeepAgent
from utils.logger import now
from stable_baselines3.common.vec_env import SubprocVecEnv


class RLTrainer:
    def __init__(self, config_path):
        with open(config_path, 'r') as f: 
            self.config = json.load(f)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dataset = EnvDataset(config_path)
        
        # 1. Detect if a previous encoder exists and load its specific configuration
        self.encoder_checkpoint, self.encoder_config = self._detect_encoder_setup()
        
        # Setup environment and agent
        self.num_envs = self.config['training']['rl']['n_envs']
        self.envs = self._make_vec_env()
        
        obs_dim = self.envs.observation_space.shape[0]
        action_dim = self.envs.action_space.shape[0]
        
        # 2. Instantiate agent with detected encoder architecture
        self.agent = DeepAgent(
            in_features=obs_dim, 
            num_companies=action_dim, 
            config=self.config, 
            encoder_config=self.encoder_config,
            learning_rate=self.config['training']['rl']['learning_rate']
        )
        self.agent.model.to(self.device)
        
        # 3. Load pretrained weights if a checkpoint exists
        if self.encoder_checkpoint:
            self._load_pretrained_weights()
        
        self.writer = SummaryWriter(log_dir=os.path.join(self.config['training']['rl']['save_path'], "logs"))

    def _detect_encoder_setup(self):
        """Searches for the best encoder and its config.json to synchronize architectures."""
        encoder_dir = self.config['models']['autoencoder']['save_path']
        if not os.path.exists(encoder_dir):
            print(f"{now()} | No encoder directory found at {encoder_dir}. Starting from scratch.")
            return None, None

        files = [f for f in os.listdir(encoder_dir) if f.endswith('.pt')]
        if not files:
            print(f"{now()} | No pretrained encoder (.pt) found in {encoder_dir}. Starting from scratch.")
            return None, None
        
        latest_file = max([os.path.join(encoder_dir, f) for f in files], key=os.path.getmtime)
        print(f"{now()} | Found pretrained encoder: {latest_file}. Loading into ActorCritic.")
        # Try to load the config from the encoder run
        config_file = os.path.join(encoder_dir, 'config.json')
        encoder_config = None
        if os.path.exists(config_file):
            try:
                with open(config_file, 'r') as f:
                    encoder_config = json.load(f)
                print(f"{now()} | Detected encoder config at {config_file}. Synchronizing architecture...")
            except Exception as e:
                print(f"{now()} | Failed to load encoder config: {e}. Falling back to default.")
        
        return latest_file, encoder_config

    def _load_pretrained_weights(self):
        """Loads encoder weights into the instantiated model."""
        print(f"{now()} | Loading pretrained weights from: {self.encoder_checkpoint}")
        try:
            self.agent.load_pretrained_encoder(self.encoder_checkpoint)
            print(f"{now()} | Encoder weights successfully integrated.")
        except Exception as e:
            print(f"{now()} | Failed to load encoder: {e}. Proceeding with random initialization.")

    def _make_vec_env(self):
        # Use top-level function for Windows spawn compatibility
        if self.num_envs > 1:
            return SubprocVecEnv([make_trading_env(self.dataset, self.config) for _ in range(self.num_envs)])
        else:
            from stable_baselines3.common.vec_env import DummyVecEnv
            return DummyVecEnv([make_trading_env(self.dataset, self.config)])

    def train(self):
        total_timesteps = self.config['training']['rl']['total_timesteps']
        n_steps = self.config['training']['rl']['n_steps']
        batch_size = self.config['training']['rl']['batch_size']
        n_epochs = self.config['training']['rl']['n_epochs']
        clip_range = self.config['training']['rl']['clip_range']
        
        obs = self.envs.reset()
        global_step = 0
        last_save_step = 0
        pbar = tqdm.tqdm(total=total_timesteps, desc=f"{now()} | RL Training")

        while global_step < total_timesteps:
            latents, portfolios, actions, log_probs, values, rewards, dones, action_hists = [], [], [], [], [], [], [], []
            self.agent.model.eval()
            for _ in range(n_steps):
                with torch.no_grad():
                    torch_obs = torch.as_tensor(obs, dtype=torch.float32).to(self.device)
                    # Agent now returns pre-encoded latents and portfolio separately
                    action, log_prob, value, z_seq, port_hist, action_hist = self.agent.get_actions(torch_obs)
                
                next_obs, reward, done, infos = self.envs.step(action)
                
                latents.append(torch.as_tensor(z_seq).to(self.device))
                portfolios.append(torch.as_tensor(port_hist).to(self.device))
                action_hists.append(torch.as_tensor(action_hist).to(self.device))
                actions.append(torch.as_tensor(action).to(self.device))
                log_probs.append(torch.as_tensor(log_prob).to(self.device))
                values.append(torch.as_tensor(value).to(self.device))
                rewards.append(torch.as_tensor(reward, dtype=torch.float32).to(self.device))
                dones.append(torch.as_tensor(done, dtype=torch.float32).to(self.device))
                
                for i, info in enumerate(infos):
                    if 'episode_metrics' in info:
                        m = info['episode_metrics']
                        self.writer.add_scalar("Episode/Total_Reward", m['total_reward'], global_step)
                        self.writer.add_scalar("Episode/Final_ROI", m['roi'], global_step)
                        self.writer.add_scalar("Episode/Relative_Gain", m['revenue'], global_step)
                        # Reset agent history ONLY for the finished environment
                        self.agent.reset_history(i)
                
                obs = next_obs
                global_step += self.num_envs
                pbar.update(self.num_envs)
            
            with torch.no_grad():
                # 2. Get value of last state for GAE
                market_dim = self.agent.model.stock_time_features
                b_market = self.agent.history_buffer[:, :, :market_dim]
                b_portfolio = self.agent.history_buffer[:, :, market_dim:]
                
                # Pre-encode only the last step's history for consistency
                bz, slen, _ = b_market.shape
                z_seq_last = self.agent.model.market_encoder(b_market.reshape(-1, market_dim)).reshape(bz, slen, -1)
                
                _, last_v, _ = self.agent.model(None, b_portfolio, self.agent.action_history, latents_seq=z_seq_last)
                last_v = last_v.flatten()
            
            advs, returns = self.agent.compute_advantages(
                torch.stack(rewards), 
                torch.stack(values).view(n_steps, self.num_envs), 
                torch.cat([torch.stack(values)[1:], last_v.unsqueeze(0)]).view(n_steps, self.num_envs), 
                torch.stack(dones)
            )
            
            # --- PPO UPDATE LOOP ---
            self.agent.model.train()
            # Ensure encoder is frozen to save computation
            for param in self.agent.model.market_encoder.parameters():
                param.requires_grad = False

            b_latents = torch.cat(latents)
            b_portfolios = torch.cat(portfolios)
            b_action_hists = torch.cat(action_hists)
            b_actions = torch.cat(actions)
            b_log_probs = torch.cat(log_probs)
            b_advs = advs.flatten()
            b_returns = returns.flatten()
            b_advs = (b_advs - b_advs.mean()) / (b_advs.std() + 1e-8)

            dataset = TensorDataset(b_latents, b_portfolios, b_action_hists, b_actions, b_log_probs, b_returns, b_advs)
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

            print(f"\n{now()} | Entrenando sobre experiencias recolectadas...")
            epoch_losses = []
            for epoch in range(n_epochs):
                for b_z, b_port, b_ah, b_a, b_lp, b_ret, b_adv in loader:
                    # Forward pass BYPASSING encoder
                    mean, val, _ = self.agent.model(None, b_port, b_ah, latents_seq=b_z)
                    std = torch.exp(self.agent.model.actor_logstd).expand_as(mean)
                    
                    dist = torch.distributions.Normal(mean, std)
                    new_log_p = dist.log_prob(b_a).sum(-1)
                    entropy = dist.entropy().mean()
                    
                    ratio = torch.exp(new_log_p - b_lp)
                    surr1 = ratio * b_adv
                    surr2 = torch.clamp(ratio, 1 - clip_range, 1 + clip_range) * b_adv
                    pol_loss = -torch.min(surr1, surr2).mean()
                    
                    val_loss = nn.MSELoss()(val.flatten(), b_ret)
                    loss = pol_loss + 0.5 * val_loss - 0.01 * entropy
                    
                    self.agent.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.agent.model.parameters(), 0.5)
                    self.agent.optimizer.step()
                    
                    epoch_losses.append([pol_loss.item(), val_loss.item(), entropy.item()])
                
                if (epoch + 1) % 1 == 0 or (epoch + 1) == n_epochs:
                    print(f"{now()} | Epoch {epoch+1}/{n_epochs} completado")
            
            # --- DETAILED LOGGING ---
            avg_losses = np.mean(epoch_losses, axis=0)
            mean_reward = torch.stack(rewards).mean().item()
            
            self.writer.add_scalar("Reward/Mean", mean_reward, global_step)
            self.writer.add_scalar("Loss/Policy", avg_losses[0], global_step)
            self.writer.add_scalar("Loss/Value", avg_losses[1], global_step)
            self.writer.add_scalar("Loss/Entropy", avg_losses[2], global_step)
            
            # Update tqdm with live metrics
            pbar.set_postfix({
                "reward": f"{mean_reward:.6f}",
                "val_loss": f"{avg_losses[1]:.4f}",
                "pol_loss": f"{avg_losses[0]:.2e}"
            })
            
            # Histogramas para observar el comportamiento del agente
            self.writer.add_histogram("Actions/Distribution", b_actions, global_step)
            self.writer.add_histogram("Values/Estimates", b_returns, global_step)
            
            # Guardar cada 1M de pasos
            if global_step - last_save_step >= 1000000:
                self.agent.save_model(global_step)
                last_save_step = global_step
        
        self.envs.close()

def make_trading_env(dataset, config):
    """Top-level factory for SubprocVecEnv compatibility."""
    def _init():
        from core.environment import TradingEnv
        return TradingEnv(dataset, config)
    return _init
