import torch.nn as nn
import torch
import torch.nn.functional as F
import json
from .layers import FullyConnected, Time2Vec, LeWMTransformerBlock, AdaLN


def count_parameters(model):
    """Helper to count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class LeWMEncoder(nn.Module):
    """Transformer Encoder following LeWorldModel (ViT-Tiny style)."""
    def __init__(self, in_features, config):
        super().__init__()
        lewm_cfg = config['models']['le_world_model']['encoder']
        self.embed_dim = lewm_cfg['embed_dim']
        self.latent_dim = config['models']['general']['latent_dimension']
        
        # Financial Data Structure
        self.num_companies = len(config['dataset']['companies'])
        self.num_features_per_company = len(config['dataset']['use_stocks'])
        
        # Separate projections for Stocks and Timestamp
        self.stock_proj = nn.Linear(self.num_features_per_company, self.embed_dim)
        self.ts_proj = nn.Linear(1, self.embed_dim)
        
        # CLS Token (Standard in ViT)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        # Transformer Layers (12 layers, 3 heads)
        self.blocks = nn.ModuleList([
            LeWMTransformerBlock(
                embed_dim=self.embed_dim, 
                nhead=lewm_cfg['num_heads'], 
                dropout=lewm_cfg['dropout']
            ) for _ in range(lewm_cfg['num_layers'])
        ])
        
        # Final Projection: [CLS] -> MLP -> LayerNorm
        self.final_proj = nn.Sequential(
            nn.Linear(self.embed_dim, self.latent_dim),
            nn.LayerNorm(self.latent_dim)
        )

    def forward(self, x):
        # x: (batch, 141)
        B = x.shape[0]
        ts = x[:, -1:] # timestamp
        stocks = x[:, :-1] # stock data (140)
        
        # 1. Project Timestamps
        ts_token = self.ts_proj(ts).unsqueeze(1) # (B, 1, embed_dim)
        
        # 2. Project Stocks per company
        # stocks is (B, 140), we want (B, 28, 5) -> (B, 28, embed_dim)
        stock_tokens = self.stock_proj(stocks.reshape(B, self.num_companies, self.num_features_per_company))
        
        # 3. Add CLS Token
        cls_token = self.cls_token.expand(B, -1, -1)
        
        # 4. Concat all tokens: [CLS] + [TS] + [STOCKS...]
        # Shape: (B, 1 + 1 + 28, embed_dim) = (B, 30, embed_dim)
        x = torch.cat([cls_token, ts_token, stock_tokens], dim=1)
        
        # 6. Transformer Processing (Market Contextualization)
        for block in self.blocks:
            x = block(x)
            
        # 7. Return only CLS token for representation
        return self.final_proj(x[:, 0])


class LeWMDecoder(nn.Module):
    """Symmetric Decoder for LeWorldModel latent space."""
    def __init__(self, latent_dim, out_features, config):
        super().__init__()
        lewm_cfg = config['models']['le_world_model']['decoder']
        # Deep MLP to reconstruct original features from latent space
        layers = []
        last_dim = latent_dim
        for units in lewm_cfg['mlp_units']:
            layers.append(FullyConnected(
                last_dim, units,
                use_activation=lewm_cfg.get('activation', 'gelu'),
                dropout_rate=lewm_cfg.get('dropout_rate', 0.0),
                use_batch_norm=lewm_cfg.get('use_batch_norm', False),
                use_bias=lewm_cfg.get('use_bias', True)
            ))
            last_dim = units
        
        layers.append(nn.Linear(last_dim, out_features))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)


class LeWMPredictor(nn.Module):
    """Transformer Predictor with AdaLN for World Modeling (z_t, a_t -> z_t+1)."""
    def __init__(self, latent_dim, portfolio_dim, config):
        super().__init__()
        lewm_cfg = config['models']['le_world_model']
        self.embed_dim = lewm_cfg['predictor']['embed_dim']
        self.history_len = lewm_cfg['history_len']
        self.num_actions = len(config['dataset']['companies'])
        
        # Input Projector: Latent Market + Portfolio -> Embed Dim
        self.projector = nn.Linear(latent_dim + portfolio_dim, self.embed_dim)
        self.pos_embedding = nn.Parameter(torch.zeros(1, self.history_len, self.embed_dim))
        
        # Transformer Blocks with AdaLN
        self.blocks = nn.ModuleList([
            LeWMTransformerBlock(
                embed_dim=self.embed_dim,
                nhead=lewm_cfg['predictor']['num_heads'],
                condition_dim=self.num_actions,
                dropout=lewm_cfg['predictor']['dropout']
            ) for _ in range(lewm_cfg['predictor']['num_layers'])
        ])
        
        # Latent Output Head: Predicted next z
        self.latent_out = nn.Linear(self.embed_dim, latent_dim)

    def forward(self, z, portfolio, action):
        # 0. Ensure 3D (B, L, D)
        if z.dim() == 2:
            z = z.unsqueeze(0)
        if portfolio.dim() == 2:
            portfolio = portfolio.unsqueeze(0)
        if action.dim() == 2:
            action = action.unsqueeze(0)
            
        B, L, _ = z.shape
        
        # 1. Create Causal Mask (Lower Triangular) based on ACTUAL seq_len (L)
        mask = torch.triu(torch.ones(L, L, device=z.device), diagonal=1).bool()
        
        # 2. Project to Embedding Space
        # z: (B, L, Latent), portfolio: (B, L, Port)
        x = torch.cat([z, portfolio], dim=-1)
        x = self.projector(x) # (B, L, Embed)
        
        # 3. Add positional embedding (slice to match L)
        # self.pos_embedding is (1, history_len, Embed)
        x = x + self.pos_embedding[:, :L, :]
        
        # 4. Transformer Blocks
        for block in self.blocks:
            x = block(x, action, attn_mask=mask)
            
        # Return predicted latent and hidden state
        return self.latent_out(x), x


class AutoEncoder(nn.Module):
    """AutoEncoder using LeWorldModel architecture (JEPA-style)."""
    def __init__(self, in_features, config):
        super().__init__()
        self.config = config
        total_features = in_features
        self.encoder = LeWMEncoder(total_features, self.config)
        
        # Predictor for Passive Prediction (using zeros for portfolio and actions)
        num_companies = len(config['dataset']['companies'])
        self.predictor = LeWMPredictor(
            latent_dim=self.encoder.latent_dim,
            portfolio_dim=num_companies + 1, # Same as RL: companies + cash
            config=self.config
        )
        
        # Decoder for Reconstruction
        self.decoder = LeWMDecoder(self.encoder.latent_dim, in_features - 1, self.config)

        # Log Parameter counts
        print(f"\n{'='*40}")
        print(f" AUTOENCODER MODEL SUMMARY")
        print(f"{'-'*40}")
        print(f" - Encoder:   {count_parameters(self.encoder):12,}")
        print(f" - Predictor: {count_parameters(self.predictor):12,}")
        print(f" - Decoder:   {count_parameters(self.decoder):12,}")
        print(f"{'-'*40}")
        print(f" TOTAL:      {count_parameters(self):12,}")
        print(f"{'='*40}\n")

    def forward(self, x, portfolio=None, action=None):
        # x can be a single state (batch, features) or a sequence (batch, seq, features)
        if x.dim() == 2:
            # Reconstruction path (single state)
            z = self.encoder(x)
            out = self.decoder(z)
            return out, z
        else:
            # Prediction path (sequence)
            batch_size, seq_len, features = x.shape
            
            # 1. Encode every step in the sequence
            # Use contiguous() to ensure memory is linear before view()
            x_flat = x.contiguous().view(-1, features)
            z_flat = self.encoder(x_flat)
            z = z_flat.contiguous().view(batch_size, seq_len, -1)
            
            # 2. Predict next states (Passive or Active)
            if portfolio is None:
                port_dim = self.predictor.projector.in_features - z.shape[-1]
                portfolio = torch.zeros(batch_size, seq_len, port_dim, device=x.device)
            if action is None:
                action = torch.zeros(batch_size, seq_len, self.predictor.num_actions, device=x.device)
                
            z_pred, h = self.predictor(z, portfolio, action)
            
            # 3. Reconstruct the latest state for AutoEncoder loss
            out = self.decoder(z[:, -1])
            
            return out, z, z_pred


class ActorCritic(nn.Module):
    def __init__(self, in_features, num_companies, config, encoder_config=None):
        super().__init__()
        self.config = config
        self.num_companies = num_companies
        
        lewm_cfg = config['models']['le_world_model']
        self.num_stock_features = len(config['dataset']['use_stocks'])
        self.market_features = num_companies * self.num_stock_features
        self.stock_time_features = self.market_features + 1
        self.portfolio_features = num_companies + 1
        self.action_dim = 2 * num_companies + 1

        embed_dim = lewm_cfg['predictor']['embed_dim']
        token_input_dim = self.num_stock_features + 1 + 1 + 3 + 3
        self.asset_encoder = self._build_head(token_input_dim, embed_dim, lewm_cfg['actor'], final_activation=True)
        self.asset_context = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=lewm_cfg['predictor']['num_heads'],
            dim_feedforward=4 * embed_dim,
            dropout=lewm_cfg['predictor']['dropout'],
            batch_first=True,
            activation='gelu',
        )
        self.temporal_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=lewm_cfg['predictor']['num_layers'],
        )
        self.sell_head = self._build_head(2 * embed_dim, 1, lewm_cfg['actor'], final_activation=False)
        self.buy_head = self._build_head(2 * embed_dim + 3, 1, lewm_cfg['actor'], final_activation=False)
        self.budget_head = self._build_head(embed_dim, 1, lewm_cfg['actor'], final_activation=False)
        self.critic_head = self._build_head(embed_dim, 1, lewm_cfg['critic'], final_activation=False)
        # Three shared exploration scales: sell signals, buy scores, budget.
        self.actor_logstd = nn.Parameter(torch.zeros(3))

        # Log Parameter counts
        print(f"\n{'='*40}")
        print(f" ACTOR-CRITIC MODEL SUMMARY")
        print(f"{'-'*40}")
        print(f" - Asset Encoder: {count_parameters(self.asset_encoder):9,}")
        print(f" - Temporal:      {count_parameters(self.temporal_encoder):9,}")
        print(f" - Sell Head:     {count_parameters(self.sell_head):9,}")
        print(f" - Buy Head:      {count_parameters(self.buy_head):9,}")
        print(f" - Critic Head:{count_parameters(self.critic_head):12,}")
        print(f"{'-'*40}")
        print(f" TOTAL:      {count_parameters(self):12,}")
        print(f"{'='*40}\n")

    def _build_head(self, input_dim, output_dim, cfg, final_activation=False):
        layers = []
        last_dim = input_dim
        for units in cfg['units']:
            layers.append(nn.Linear(last_dim, units, bias=cfg.get('use_bias', True)))
            layers.append(nn.LayerNorm(units))
            layers.append(self._activation(cfg.get('activation', 'gelu')))
            if cfg.get('dropout_rate', 0.0) > 0:
                layers.append(nn.Dropout(cfg.get('dropout_rate')))
            last_dim = units
        
        layers.append(nn.Linear(last_dim, output_dim))
        if final_activation:
            layers.append(nn.Tanh())
        return nn.Sequential(*layers)

    def _activation(self, name):
        if name == 'silu':
            return nn.SiLU()
        if name == 'relu':
            return nn.ReLU()
        if name == 'leaky_relu':
            return nn.LeakyReLU(0.2)
        return nn.GELU()

    def split_observation(self, obs_seq):
        market = obs_seq[..., :self.market_features]
        inventory = obs_seq[..., self.market_features:self.market_features + self.num_companies]
        balance = obs_seq[..., self.market_features + self.num_companies:self.market_features + self.num_companies + 1]
        timestamp = obs_seq[..., -1:]
        return market, inventory, balance, timestamp

    def split_action(self, action_seq):
        sell = action_seq[..., :self.num_companies]
        buy = action_seq[..., self.num_companies:2 * self.num_companies]
        budget = action_seq[..., -1:]
        return sell, buy, budget

    def encode_assets(self, obs_seq, action_seq):
        market, inventory, balance, timestamp = self.split_observation(obs_seq)
        sell_hist, buy_hist, budget_hist = self.split_action(action_seq)
        batch, seq_len, _ = obs_seq.shape
        stocks = market.reshape(batch, seq_len, self.num_companies, self.num_stock_features)
        inventory = inventory.unsqueeze(-1)
        cash = balance.unsqueeze(2).expand(-1, -1, self.num_companies, -1)
        time = timestamp.unsqueeze(2).expand(-1, -1, self.num_companies, -1)
        budget = budget_hist.unsqueeze(2).expand(-1, -1, self.num_companies, -1)
        actions = torch.stack([sell_hist, buy_hist], dim=-1)
        last_action = torch.cat([actions, budget], dim=-1)
        token_input = torch.cat([stocks, inventory, cash, time, last_action], dim=-1)
        flat = token_input.reshape(batch * seq_len * self.num_companies, -1)
        asset_embeddings = self.asset_encoder(flat).reshape(batch, seq_len, self.num_companies, -1)
        asset_embeddings = self.asset_context(asset_embeddings)
        global_seq = asset_embeddings.mean(dim=2)
        global_context = self.temporal_encoder(global_seq)[:, -1]
        latest_assets = asset_embeddings[:, -1]
        return latest_assets, global_context

    def forward(self, obs_seq, action_seq, latents_seq=None):
        latest_assets, global_context = self.encode_assets(obs_seq, action_seq)
        repeated_global = global_context.unsqueeze(1).expand(-1, self.num_companies, -1)
        actor_input = torch.cat([latest_assets, repeated_global], dim=-1)

        sell_logits = self.sell_head(actor_input).squeeze(-1)
        sell_mean = torch.tanh(sell_logits)
        sold_strength = torch.relu(sell_mean).unsqueeze(-1)
        sold_mask = (sell_mean > self.config.get('policy', {}).get('sell_threshold', 0.1)).float().unsqueeze(-1)
        post_sell_context = torch.cat([sold_strength, sold_mask, sell_mean.unsqueeze(-1)], dim=-1)

        buy_input = torch.cat([actor_input, post_sell_context], dim=-1)
        buy_mean = torch.tanh(self.buy_head(buy_input).squeeze(-1))
        budget_mean = torch.tanh(self.budget_head(global_context))
        action_mean = torch.cat([sell_mean, buy_mean, budget_mean], dim=-1)
        value = self.critic_head(global_context)
        return action_mean, value, global_context
