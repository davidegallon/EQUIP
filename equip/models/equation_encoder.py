"""Learn a pooled vector from the canonical prefix expression of an operator."""
import torch
from torch import nn

from ..physics.tokenization import EquationTokenizer, MAX_TOKENS, VOCAB
from .attention import Attention, ExplicitLayerNorm


class EquationBlock(nn.Module):
    """Pre-normalized attention with a padding mask and differentiable primitive ops."""

    def __init__(self, width, heads):
        super().__init__()
        self.norm_attention = ExplicitLayerNorm(width)
        self.attention = Attention(width, heads)
        self.norm_ff = ExplicitLayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2*width), nn.GELU(), nn.Linear(2*width, width))

    def forward(self, tokens, key_bias):
        normed = self.norm_attention(tokens)
        tokens = tokens + self.attention(normed, normed, bias=key_bias)
        return tokens + self.ff(self.norm_ff(tokens))


class EquationEncoder(nn.Module):
    def __init__(self, output_width):
        super().__init__()
        width = 64
        self.tokenizer = EquationTokenizer()
        self.embedding = nn.Embedding(len(VOCAB), width, padding_idx=VOCAB["PAD"])
        self.positions = nn.Parameter(torch.randn(MAX_TOKENS, width) * 0.02)
        self.number = nn.Sequential(nn.Linear(2, width), nn.GELU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList([EquationBlock(width, heads=4) for _ in range(2)])
        self.out = nn.Sequential(ExplicitLayerNorm(width), nn.Linear(width, output_width))

    def pool_tokens(self, ids, values, padding_mask):
        # The same continuous map embeds multipliers and explicit power exponents.
        # Roles come from the surrounding operators and learned token positions.
        features = torch.stack((values / 100., values.sign() * torch.log1p(values.abs())), dim=-1)
        number = self.number(features)
        tokens = self.embedding(ids) + self.positions[:ids.shape[1]]
        tokens = tokens + number * ids.eq(VOCAB["COEF"]).unsqueeze(-1)
        key_bias = torch.zeros_like(values).masked_fill(padding_mask, float("-inf"))[:, None, None, :]
        for block in self.blocks:
            tokens = block(tokens, key_bias)
        valid = (~padding_mask).unsqueeze(-1)
        pooled = (tokens * valid).sum(dim=1) / valid.sum(dim=1)
        return self.out(pooled)

    def forward(self, coefficients):
        return self.pool_tokens(*self.tokenizer(coefficients))
