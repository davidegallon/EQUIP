"""Normalize latent coordinates using statistics fitted on the training split."""
import torch
from torch import nn


class StandardizedAE(nn.Module):
    """Expose the frozen autoencoder in diffusion coordinates."""

    def __init__(self, network, mean, std):
        super().__init__()
        self.network = network
        self.config = network.config
        if (tuple(mean.shape) != self.config.latent_shape or mean.shape != std.shape
                or not torch.isfinite(mean).all() or not torch.isfinite(std).all()
                or not (std > 0).all()):
            raise ValueError("Invalid training coordinate statistics")
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def encode(self, normalized_fields, coeff):
        return (self.network.encode(normalized_fields, coeff) - self.mean) / self.std

    def prepare_context(self, latent, coeff):
        return self.network.prepare_context(latent * self.std + self.mean, coeff)

    def decode_context(self, context, coords):
        return self.network.decode_context(context, coords)
