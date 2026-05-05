import torch.nn as nn
import torch


def get_activation_function(activation):
    if activation == 'relu':
        return nn.ReLU(inplace=False)
    elif activation == 'gelu':
        return nn.GELU(approximate='none')
    elif activation == 'sigmoid':
        return nn.Sigmoid()
    elif activation == 'softmax':
        return nn.Softmax(dim=-1)
    elif activation == 'silu':
        return nn.SiLU(inplace=False)
    elif activation == 'tanh':
        return nn.Tanh()
    elif activation == 'leaky_relu':
        return nn.LeakyReLU(negative_slope=0.2, inplace=False)
    elif activation == 'none':
        return nn.Identity()
    else:
        raise ValueError(f'Activation function {activation} is not implemented.')


class Swish(nn.Module):
    def __init__(self):
        super().__init__()
        self.beta = nn.Parameter(torch.ones(1), requires_grad=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, inputs):
        return inputs * self.sigmoid(self.beta * inputs)


class SwiGLU(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.dense = nn.Linear(
            in_features=num_features,
            out_features=2 * num_features,
            bias=True
        )
        self.swish = Swish()

    def forward(self, inputs):
        outputs = self.dense(inputs)
        outputs_1, outputs_2 = outputs.chunk(2, dim=-1)
        outputs = self.swish(outputs_1) * outputs_2
        return outputs


class FullyConnected(nn.Module):
    def __init__(self,
                 in_features,
                 out_features,
                 use_bias=False,
                 use_activation='gelu',
                 dropout_rate=0.1,
                 norm_layer=nn.LayerNorm):
        super().__init__()
        self.dense = nn.Linear(
            in_features=in_features,
            out_features=out_features,
            bias=use_bias
        )
        self.normalization = norm_layer(out_features) if not use_bias else None
        self.activation = SwiGLU(
            num_features=out_features
        ) if use_activation == 'swiglu' else get_activation_function(
            activation=use_activation
        )
        self.dropout = nn.Dropout(
            p=dropout_rate,
            inplace=False
        ) if dropout_rate > 0 else None

    def forward(self, inputs):
        outputs = self.dense(inputs)
        if self.normalization is not None:
            outputs = self.normalization(outputs)
        if self.activation is not None:
            outputs = self.activation(outputs)
        if self.dropout is not None:
            outputs = self.dropout(outputs)
        return outputs


class Time2Vec(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.out_features = out_features
        self.w0 = nn.Parameter(torch.randn(in_features, 1))
        self.b0 = nn.Parameter(torch.randn(1))
        self.w = nn.Parameter(torch.randn(in_features, out_features - 1))
        self.b = nn.Parameter(torch.randn(out_features - 1))
        self.f = torch.sin

    def forward(self, x):
        v1 = self.f(torch.matmul(x, self.w) + self.b)
        v2 = torch.matmul(x, self.w0) + self.b0
        return torch.cat([v1, v2], dim=-1)


class TransformerEncoderBlock(nn.Module):
    def __init__(self, num_heads, projection_dimension, dropout_rate=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(projection_dimension)
        self.attn = nn.MultiheadAttention(
            embed_dim=projection_dimension,
            num_heads=num_heads,
            dropout=dropout_rate,
            batch_first=True
        )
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
        x = x + res
        return x
