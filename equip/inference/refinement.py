"""Optimize only the spatial latent, with a fresh Adam state."""
import torch

from .guidance import _apply_update, _row_weights


def refine(ae, latent, batch, generators, obs_energy, settings):
    opt = torch.optim.Adam([latent], lr=settings["learning_rate"])
    weight = _row_weights(settings["pde_weight"], batch)
    for _ in range(settings["updates"]):
        _apply_update(ae, latent, opt, latent, batch, generators, settings["pde_points"],
                      weight, obs_energy, settings["chunk_size"], 256)
    return latent.detach()
