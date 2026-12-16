"""Pre-Euler measurement and physics guidance in standardized latent coordinates."""
import torch
from torch import nn

from .guidance import OBSERVATION_EPSILON, _apply_update, _rngs, _row_weights
from .refinement import refine


@torch.enable_grad()
def sample(ae, edm, batch, recipe):
    batch.validate()
    guide = recipe["guidance"]
    steps = recipe["diffusion"]["steps"]
    rho = recipe["diffusion"]["rho"]
    weight = _row_weights(guide["pde_weight"], batch)
    obs_energy = (batch.values.double().square().mean(1) + OBSERVATION_EPSILON).to(batch.coeff)
    generators = _rngs(batch.seeds, 17003)
    with torch.no_grad():
        equation = edm.prepare_equation(batch.coeff)
    noise = torch.stack([torch.randn(ae.config.latent_shape, generator=g, dtype=batch.coeff.dtype)
                         for g in _rngs(batch.seeds, 0)])
    sigma_min, sigma_max = edm.config.sigma_min, edm.config.sigma_max
    latent = nn.Parameter(noise.to(batch.coeff) * sigma_max)
    opt = torch.optim.Adam([latent], lr=guide["learning_rate"])
    rank = torch.arange(steps, device=latent.device, dtype=latent.dtype) / (steps - 1)
    start, end = sigma_max ** (1 / rho), sigma_min ** (1 / rho)
    positive = (start + rank * (end - start)) ** rho
    levels = torch.cat((positive, positive.new_zeros(1)))
    for i, sigma in enumerate(positive):
        for _ in range(guide["updates_per_step"]):
            estimate = edm.denoise_prepared(latent, sigma, equation)
            _apply_update(ae, estimate, opt, latent, batch, generators, guide["pde_points"],
                          weight, obs_energy, guide["chunk_size"], 500)
        with torch.no_grad():
            clean = edm.denoise_prepared(latent, sigma, equation)
            latent.add_((levels[i + 1] - sigma) * (latent - clean) / sigma)
    guided = latent.detach().clone()
    final = refine(ae, latent, batch, generators, obs_energy, recipe["refinement"])
    if not torch.isfinite(guided).all() or not torch.isfinite(final).all():
        raise FloatingPointError("Nonfinite latent reconstruction")
    return guided, final


@torch.no_grad()
def decode_grid(ae, latent, batch, size):
    """Return physical fields [batch,channel,x,y] on an endpoint-inclusive grid."""
    axis = torch.linspace(0., 1., size, device=batch.coeff.device)
    xy = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1).reshape(-1, 2)
    ctx = ae.prepare_context(latent, batch.coeff)
    fields = [ae.decode_context(ctx, part.expand(len(latent), -1, -1)) * batch.scales[:, None]
              for part in xy.split(256)]
    return axis, torch.cat(fields, dim=1).transpose(1, 2).reshape(len(latent), 2, size, size)
