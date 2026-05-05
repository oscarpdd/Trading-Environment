import torch
import torch.nn as nn
import torch.nn.functional as F

def get_activation_function(activation):
    if activation == 'relu':
        return nn.ReLU()
    elif activation == 'gelu':
        return nn.GELU()
    elif activation == 'sigmoid':
        return nn.Sigmoid()
    elif activation == 'softmax':
        return nn.Softmax(dim=-1)
    elif activation == 'tanh':
        return nn.Tanh()
    elif activation == 'leaky_relu':
        return nn.LeakyReLU(negative_slope=0.2)
    elif activation == 'silu':
        return nn.SiLU()
    elif activation == 'none':
        return nn.Identity()
    else:
        raise ValueError(f'Activation function {activation} is not implemented.')

class FullyConnected(nn.Module):
    def __init__(self, in_features, out_features, use_activation='silu', dropout_rate=0.0, use_batch_norm=False, use_bias=True):
        super().__init__()
        layers = []
        layers.append(nn.Linear(in_features, out_features, bias=use_bias))
        if use_batch_norm:
            layers.append(nn.BatchNorm1d(out_features))
        if use_activation:
            layers.append(get_activation_function(use_activation))
        if dropout_rate > 0:
            layers.append(nn.Dropout(dropout_rate))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class Time2Vec(nn.Module):
    def __init__(self, kernel_size=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.w = nn.Parameter(torch.randn(1, kernel_size))
        self.b = nn.Parameter(torch.randn(1, kernel_size))
        self.w_linear = nn.Parameter(torch.randn(1, 1))
        self.b_linear = nn.Parameter(torch.randn(1, 1))

    def forward(self, x):
        linear = x * self.w_linear + self.b_linear
        periodic = torch.sin(x * self.w + self.b)
        return torch.cat([linear, periodic], dim=-1)

class AdaLN(nn.Module):
    """Adaptive Layer Normalization modulated by a condition vector."""
    def __init__(self, embed_dim, cond_dim):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.modulation = nn.Sequential(
            nn.GELU(),
            nn.Linear(cond_dim, 2 * embed_dim)
        )
        # Initialize modulation to near-zero/identity
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x, cond):
        # x: (B, L, D), cond: (B, L, C)
        B, L, D = x.shape
        mod = self.modulation(cond) # (B, L, 2*D)
        gamma, beta = mod.chunk(2, dim=-1)
        
        x = self.norm(x)
        return x * (1 + gamma) + beta

class LeWMTransformerBlock(nn.Module):
    """Transformer Block with optional Adaptive Layer Norm (AdaLN)."""
    def __init__(self, embed_dim, nhead, condition_dim=28, dropout=0.1):
        super().__init__()
        # AdaLN modulation based on condition_dim (e.g., actions)
        self.norm1 = AdaLN(embed_dim, condition_dim) 
        self.attn = nn.MultiheadAttention(embed_dim, nhead, dropout=dropout, batch_first=True)
        self.norm2 = AdaLN(embed_dim, condition_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, cond=None, attn_mask=None):
        # Attention path
        nx = self.norm1(x, cond) if cond is not None else self.norm1.norm(x)
        
        # Dimension Check/Guard for Mask
        if attn_mask is not None and nx.shape[1] != attn_mask.shape[0]:
            if nx.shape[0] == attn_mask.shape[0]:
                nx = nx.transpose(0, 1)

        attn_out, _ = self.attn(nx, nx, nx, attn_mask=attn_mask, need_weights=False)
        x = x + attn_out
        
        # MLP path
        nx = self.norm2(x, cond) if cond is not None else self.norm2.norm(x)
        x = x + self.mlp(nx)
        return x

class TransformerEncoderBlock(nn.Module):
    """Standard Transformer Block (No AdaLN)."""
    def __init__(self, num_heads, projection_dimension, dropout_rate=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(projection_dimension)
        self.attn = nn.MultiheadAttention(projection_dimension, num_heads, dropout=dropout_rate, batch_first=True)
        self.norm2 = nn.LayerNorm(projection_dimension)
        self.mlp = nn.Sequential(
            nn.Linear(projection_dimension, 2 * projection_dimension),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(2 * projection_dimension, projection_dimension),
            nn.Dropout(dropout_rate)
        )

    def forward(self, x):
        res = x
        x = self.norm1(x)
        x, _ = self.attn(x, x, x)
        x = x + res
        res = x
        x = self.norm2(x)
        x = self.mlp(x)
        return x + res
