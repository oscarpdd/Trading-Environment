import torch.nn as nn
import torch
import json
import os
from layers import FullyConnected, Time2Vec, TransformerEncoderBlock


class Encoder(nn.Module):
    def __init__(self,
                 in_features,
                 mlp_units=(512, 256, 128),
                 latent_dimension=128,
                 dropout_rate=0.1):
        super().__init__()
        layers = []
        last_dim = in_features
        for units in mlp_units:
            layers.append(FullyConnected(last_dim, units, dropout_rate=dropout_rate))
            last_dim = units
        self.mlp = nn.Sequential(*layers)
        self.latent = FullyConnected(last_dim, latent_dimension, use_activation='sigmoid')

    def forward(self, x):
        x = self.mlp(x)
        return self.latent(x)


class Decoder(nn.Module):
    def __init__(self,
                 latent_dimension,
                 out_features,
                 mlp_units=(128, 256, 512),
                 dropout_rate=0.1):
        super().__init__()
        layers = []
        last_dim = latent_dimension
        for units in mlp_units:
            layers.append(FullyConnected(last_dim, units, dropout_rate=dropout_rate))
            last_dim = units
        self.mlp = nn.Sequential(*layers)
        self.output = FullyConnected(last_dim, out_features, use_activation='none')

    def forward(self, x):
        x = self.mlp(x)
        return self.output(x)


class TimeEncoder(nn.Module):
    def __init__(self,
                 in_features,
                 time_window_size=8,
                 latent_dimension=128,
                 num_transformer_layers=6,
                 num_heads=8,
                 dropout_rate=0.1):
        super().__init__()
        self.t2v = Time2Vec(1, 16) # Simple time encoding
        self.projection = nn.Linear(in_features - 1 + 16, 128)
        self.transformer = nn.ModuleList([
            TransformerEncoderBlock(num_heads, 128, dropout_rate)
            for _ in range(num_transformer_layers)
        ])
        self.flatten = nn.Flatten()
        self.mlp = Encoder(128 * time_window_size, latent_dimension=latent_dimension)

    def forward(self, x):
        # x shape: (batch, time, features)
        # last feature is time
        time = x[..., -1:]
        stocks = x[..., :-1]
        time_enc = self.t2v(time)
        x = torch.cat([stocks, time_enc], dim=-1)
        x = self.projection(x)
        for block in self.transformer:
            x = block(x)
        x = self.flatten(x)
        return self.mlp(x)


class AutoEncoder(nn.Module):
    def __init__(self, config_path):
        super().__init__()
        with open(config_path, 'r') as file:
            self.config = json.load(file)
        
        mode = self.config['mode']
        in_features = len(self.config['dataset']['companies']) * len(self.config['dataset']['use_stocks'])
        latent_dim = self.config['models']['general']['latent_dimension']
        
        if mode == 'encoder':
            self.encoder = Encoder(in_features, latent_dimension=latent_dim)
            self.decoder = Decoder(latent_dim, in_features)
        else:
            self.encoder = TimeEncoder(in_features + 1, latent_dimension=latent_dim)
            self.decoder = Decoder(latent_dim, in_features)

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)

    def save_models(self, path):
        torch.save(self.state_dict(), path)

    def load_models(self, path):
        self.load_state_dict(torch.load(path))
