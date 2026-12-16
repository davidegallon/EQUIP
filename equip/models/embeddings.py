"""Spatial features for latent regions and continuous decoder queries."""
import math

import torch
from torch import nn


def position_features(coords, frequencies):
    """Raw coordinates distinguish edges; trigonometric features are not a BC."""
    bands = (2.0 ** torch.arange(frequencies, dtype=coords.dtype, device=coords.device))
    phase = math.pi * coords.unsqueeze(-1) * bands
    return torch.cat((coords, phase.sin().flatten(-2), phase.cos().flatten(-2)), dim=-1)


class NonperiodicRBFEmbedding(nn.Module):
    """Smooth separable interpolation; distances never wrap at the boundary."""

    def __init__(self, config):
        super().__init__()
        self.register_buffer("x_centers", torch.linspace(0., 1., config.decoder_grid_x))
        self.register_buffer("y_centers", torch.linspace(0., 1., config.decoder_grid_y))
        self.hx = config.bandwidth_x_cells / (config.decoder_grid_x - 1)
        self.hy = config.bandwidth_y_cells / (config.decoder_grid_y - 1)
        self.grid_features = nn.Parameter(torch.randn(config.decoder_grid_x,
                                                       config.decoder_grid_y, config.width) * .02)

    def forward(self, coords):
        dx = coords[..., 0, None] - self.x_centers
        dy = coords[..., 1, None] - self.y_centers
        wx = torch.softmax(-dx.square() / (2 * self.hx**2), dim=-1)
        wy = torch.softmax(-dy.square() / (2 * self.hy**2), dim=-1)
        features = torch.einsum("bqi,ijd->bqjd", wx, self.grid_features)
        return torch.einsum("bqj,bqjd->bqd", wy, features)
