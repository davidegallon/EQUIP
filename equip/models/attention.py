"""Attention primitives compatible with higher spatial derivatives."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class ExplicitLayerNorm(nn.Module):
    """Biased-variance LayerNorm expressed in differentiable primitive ops.

    This avoids relying on the fused LayerNorm higher-order backward path.
    It is used consistently during training and inference, not patched after
    training. Float64 derivative checks should be performed with model.double().
    """

    def __init__(self, width, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        centered = x - x.mean(dim=-1, keepdim=True)
        variance = centered.square().mean(dim=-1, keepdim=True)
        return centered * torch.rsqrt(variance + self.eps) * self.weight + self.bias


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads, self.head_dim = heads, width // heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)

    def forward(self, queries, keys, values=None, bias=None):
        values = keys if values is None else values
        b, nq, width = queries.shape
        nk = keys.shape[1]
        q = self.query(queries).reshape(b, nq, self.heads, self.head_dim).transpose(1, 2)
        k = self.key(keys).reshape(b, nk, self.heads, self.head_dim).transpose(1, 2)
        v = self.value(values).reshape(b, nk, self.heads, self.head_dim).transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if bias is not None:
            logits = logits + bias
        result = torch.matmul(logits.softmax(dim=-1), v)
        return self.output(result.transpose(1, 2).reshape(b, nq, width))


class SelfBlock(nn.Module):
    def __init__(self, config, expansion=2):
        super().__init__()
        w = config.width
        self.norm_attention = ExplicitLayerNorm(w, config.layernorm_eps)
        self.attention = Attention(w, config.heads)
        self.norm_ff = ExplicitLayerNorm(w, config.layernorm_eps)
        self.ff = nn.Sequential(nn.Linear(w, expansion * w), nn.GELU(),
                                nn.Linear(expansion * w, w))

    def forward(self, tokens):
        normalized = self.norm_attention(tokens)
        tokens = tokens + self.attention(normalized, normalized)
        return tokens + self.ff(self.norm_ff(tokens))


class CrossBlock(nn.Module):
    """No attention between query points: autograd returns pointwise derivatives."""

    def __init__(self, config):
        super().__init__()
        w = config.width
        self.norm_query = ExplicitLayerNorm(w, config.layernorm_eps)
        self.norm_key = ExplicitLayerNorm(w, config.layernorm_eps)
        self.attention = Attention(w, config.heads)
        self.norm_ff = ExplicitLayerNorm(w, config.layernorm_eps)
        self.ff = nn.Sequential(nn.Linear(w, 2*w), nn.GELU(), nn.Linear(2*w, w))
        self.distance_strength = nn.Parameter(torch.zeros(config.heads, 2))

    def forward(self, query, context, coords, centers):
        distances = (coords[:, :, None] - centers[None, None]).square()
        bias = -torch.einsum("bqkc,hc->bhqk", distances, F.softplus(self.distance_strength))
        query = query + self.attention(self.norm_query(query), self.norm_key(context),
                                      values=context, bias=bias)
        return query + self.ff(self.norm_ff(query))
