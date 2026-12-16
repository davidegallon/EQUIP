"""Chunked observation and self-normalized PDE gradients for independent cases."""
from dataclasses import dataclass

import torch

from ..models.autoencoder import PreparedContext
from ..models.config import COEFFICIENT_NAMES
from ..physics.derivatives import derivatives_from_predictions
from ..physics.operators import residual_from_derivatives


OBSERVATION_EPSILON = 1e-12
PDE_EPSILON = 1e-12


@dataclass(frozen=True)
class PublicBatch:
    """Sparse observations, physical scales, equation coefficients and per-case seeds."""
    coeff: torch.Tensor
    scales: torch.Tensor
    xy: torch.Tensor
    values: torch.Tensor
    channel: int
    seeds: object

    def validate(self):
        count = self.coeff.shape[0]
        tensors = (self.coeff, self.scales, self.xy, self.values)
        if (count < 1 or self.coeff.shape != (count, len(COEFFICIENT_NAMES))
                or self.scales.shape != (count, 2) or self.xy.ndim != 3
                or self.xy.shape[0] != count or self.xy.shape[1] < 1 or self.xy.shape[2] != 2
                or self.values.shape != self.xy.shape[:2] or self.channel not in (0, 1)):
            raise ValueError("Invalid coefficient, scale or sparse observation layout")
        if (len(self.seeds) != count or self.coeff.dtype not in (torch.float32, torch.float64)
                or any(t.dtype != self.coeff.dtype or t.device != self.coeff.device for t in tensors)
                or any(not torch.isfinite(t).all() for t in tensors)
                or (self.scales <= 0).any() or ((self.xy < 0) | (self.xy > 1)).any()):
            raise ValueError("Invalid inference inputs, units or per-row seeds")


def _row_weights(value, batch):
    weight = torch.as_tensor(value, dtype=batch.coeff.dtype, device=batch.coeff.device)
    if weight.numel() == 1:
        weight = weight.reshape(1).expand(len(batch.coeff))
    if weight.shape != (len(batch.coeff),) or not torch.isfinite(weight).all() or (weight < 0).any():
        raise ValueError("PDE weights must be finite, nonnegative, and scalar or [B]")
    return weight.detach()


def _rngs(seeds, offset):
    return [torch.Generator(device="cpu").manual_seed(int(seed) + offset) for seed in seeds]


def _points(generators, count, like):
    return torch.stack([torch.rand((count, 2), dtype=like.dtype, generator=g)
                        for g in generators]).to(like.device)


def _backward(ae, clean, z, batch, pde_xy, weight, obs_energy, chunk, obs_chunk=256):
    """One VJP through the AE/EDM. Sum independent case losses before Adam."""
    prepared = ae.prepare_context(clean, batch.coeff)
    original = prepared.tokens
    context = original.detach().requires_grad_(True)
    proxy = PreparedContext(context, prepared.helmholtz)
    sums = context.new_zeros(len(z), dtype=torch.float64)
    for part in pde_xy.split(chunk, dim=1):
        xy = part.detach().requires_grad_(True)
        fields = ae.decode_context(proxy, xy)
        values = derivatives_from_predictions(fields, xy, batch.scales)
        r = residual_from_derivatives(values, batch.coeff)
        sums += r.detach().double().square().sum(dim=1)
        (r.square().sum() / pde_xy.shape[1]).backward(inputs=[context])
    # Chunking changes only memory. Normalize once per case over ALL collocation points.
    factor = (weight / (sums / pde_xy.shape[1] + PDE_EPSILON)).to(context)
    context.grad.mul_(factor.reshape(-1, *([1] * (context.ndim - 1))))
    obs_count = batch.xy.shape[1]
    for coords, measured in zip(batch.xy.split(obs_chunk, dim=1), batch.values.split(obs_chunk, dim=1)):
        predicted = ae.decode_context(proxy, coords)[..., batch.channel]
        err = predicted * batch.scales[:, batch.channel, None] - measured
        (err.square().sum(dim=1) / (obs_count * obs_energy)).sum().backward(inputs=[context])
    torch.autograd.backward(original, context.grad, inputs=[z])


def _apply_update(ae, estimate, opt, z, batch, generators, count, weight, obs_energy, chunk, obs_chunk):
    opt.zero_grad(set_to_none=True)
    points = _points(generators, count, batch.coeff)
    _backward(ae, estimate, z, batch, points, weight, obs_energy, chunk, obs_chunk)
    opt.step()
