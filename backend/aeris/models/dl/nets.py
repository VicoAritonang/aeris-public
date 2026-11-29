"""Tabular neural architectures (docs/05 §3): MLP, ResNet-MLP, RealMLP-style, TabM (BatchEnsemble), FT-Transformer."""

from __future__ import annotations

import math

import torch
from torch import nn


class SmoothClip(nn.Module):
    """RealMLP smooth clipping: x / sqrt(1 + (x/3)^2)."""

    def forward(self, x):
        return x / torch.sqrt(1 + (x / 3) ** 2)


class PeriodicEmbedding(nn.Module):
    """PLR embeddings (periodic -> linear -> ReLU), one per numeric feature (Gorishniy et al. 2022)."""

    def __init__(self, n_features: int, n_freq: int = 16, d_out: int = 8, sigma: float = 0.1):
        super().__init__()
        self.coef = nn.Parameter(torch.randn(n_features, n_freq) * sigma)
        self.lin_w = nn.Parameter(torch.randn(n_features, 2 * n_freq, d_out) / math.sqrt(2 * n_freq))
        self.lin_b = nn.Parameter(torch.zeros(n_features, d_out))
        self.d_out = d_out

    def forward(self, x):  # (B, F) -> (B, F*d_out)
        v = 2 * math.pi * self.coef[None] * x[..., None]
        z = torch.cat([torch.cos(v), torch.sin(v)], dim=-1)  # B,F,2k
        out = torch.einsum("bfk,fkd->bfd", z, self.lin_w) + self.lin_b
        return torch.relu(out).flatten(1)


class MLP(nn.Module):
    def __init__(self, d_in, d_out, n_layers=2, width=256, dropout=0.1, activation="relu"):
        super().__init__()
        act = {"relu": nn.ReLU, "selu": nn.SELU, "gelu": nn.GELU, "mish": nn.Mish}[activation]
        layers: list[nn.Module] = []
        d = d_in
        for _ in range(n_layers):
            layers += [nn.Linear(d, width), act(), nn.Dropout(dropout)]
            d = width
        layers.append(nn.Linear(d, d_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ResBlock(nn.Module):
    def __init__(self, d, hidden, dropout):
        super().__init__()
        self.norm = nn.BatchNorm1d(d)
        self.f = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, d),
                               nn.Dropout(dropout))

    def forward(self, x):
        return x + self.f(self.norm(x))


class ResNetMLP(nn.Module):
    def __init__(self, d_in, d_out, n_blocks=3, width=256, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(d_in, width)
        self.blocks = nn.Sequential(*[ResBlock(width, 2 * width, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.BatchNorm1d(width), nn.ReLU(), nn.Linear(width, d_out))

    def forward(self, x):
        return self.head(self.blocks(self.inp(x)))


class RealMLP(nn.Module):
    """RealMLP-style (Holzmüller et al. 2024): smooth clip + PLR embeddings + scaled MLP with SELU, dropout."""

    def __init__(self, d_in, d_out, n_layers=3, width=256, dropout=0.15, plr_sigma=0.1, n_freq=16, d_emb=8):
        super().__init__()
        self.clip = SmoothClip()
        self.emb = PeriodicEmbedding(d_in, n_freq=n_freq, d_out=d_emb, sigma=plr_sigma)
        self.scale = nn.Parameter(torch.ones(d_in * d_emb))  # learnable per-feature scaling (front scale)
        self.mlp = MLP(d_in * d_emb, d_out, n_layers=n_layers, width=width, dropout=dropout, activation="selu")

    def forward(self, x):
        return self.mlp(self.emb(self.clip(x)) * self.scale)


class LinearBE(nn.Module):
    """BatchEnsemble linear: shared W with rank-1 per-member adapters (TabM)."""

    def __init__(self, d_in, d_out, k):
        super().__init__()
        self.k = k
        self.weight = nn.Parameter(torch.empty(d_in, d_out))
        nn.init.kaiming_uniform_(self.weight.T, a=math.sqrt(5))
        self.r = nn.Parameter(torch.ones(k, d_in) + 0.1 * torch.randn(k, d_in) * 0.5)
        self.s = nn.Parameter(torch.ones(k, d_out) + 0.1 * torch.randn(k, d_out) * 0.5)
        self.bias = nn.Parameter(torch.zeros(k, d_out))

    def forward(self, x):  # x: (B, k, d_in)
        return ((x * self.r) @ self.weight) * self.s + self.bias


class TabM(nn.Module):
    """TabM (Gorishniy et al. 2024/25): parameter-efficient ensemble of k MLPs; prediction = mean over members."""

    def __init__(self, d_in, d_out, n_blocks=3, d_block=256, dropout=0.1, k=32, num_emb="periodic", plr_sigma=0.1):
        super().__init__()
        self.k = k
        self.emb = PeriodicEmbedding(d_in, d_out=8, sigma=plr_sigma) if num_emb == "periodic" else None
        d = d_in * 8 if self.emb is not None else d_in
        layers = []
        for _ in range(n_blocks):
            layers.append(LinearBE(d, d_block, k))
            d = d_block
        self.layers = nn.ModuleList(layers)
        self.drop = nn.Dropout(dropout)
        self.head = LinearBE(d, d_out, k)

    def forward_members(self, x):
        if self.emb is not None:
            x = self.emb(x)
        h = x[:, None, :].expand(-1, self.k, -1)
        for layer in self.layers:
            h = self.drop(torch.relu(layer(h)))
        return self.head(h)  # (B, k, d_out)

    def forward(self, x):
        return self.forward_members(x).mean(dim=1)


class FTTransformer(nn.Module):
    """FT-Transformer (Gorishniy et al. 2021): per-feature linear tokenizer + [CLS] + Transformer encoder."""

    def __init__(self, d_in, d_out, n_blocks=3, d_token=96, n_heads=8, attn_dropout=0.2, ffn_dropout=0.1):
        super().__init__()
        d_token = max(n_heads, (d_token // n_heads) * n_heads)
        self.w = nn.Parameter(torch.randn(d_in, d_token) / math.sqrt(d_token))
        self.b = nn.Parameter(torch.zeros(d_in, d_token))
        self.cls = nn.Parameter(torch.randn(1, 1, d_token) / math.sqrt(d_token))
        layer = nn.TransformerEncoderLayer(d_token, n_heads, dim_feedforward=int(d_token * 4 / 3) * 2,
                                           dropout=ffn_dropout, batch_first=True, norm_first=True, activation="gelu")
        layer.self_attn.dropout = attn_dropout
        self.encoder = nn.TransformerEncoder(layer, n_blocks, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_token), nn.ReLU(), nn.Linear(d_token, d_out))

    def forward(self, x):
        tok = x[..., None] * self.w[None] + self.b[None]  # B,F,d
        tok = torch.cat([self.cls.expand(x.shape[0], -1, -1), tok], dim=1)
        h = self.encoder(tok)
        return self.head(h[:, 0])
