"""Equation-conditioned EDM on coordinate-standardized spatial latents."""
from copy import deepcopy
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn

from .attention import Attention
from .config import COEFFICIENT_NAMES, ModelConfig
from .embeddings import position_features
from .equation_encoder import EquationEncoder


@dataclass(frozen=True)
class EDMArchitectureConfig:
    """EDM capacity is independent of the trained AE hidden width/depth."""
    width: int = 128
    heads: int = 8
    depth: int = 6
    position_frequencies: int = 6

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.width < 2 or self.width % self.heads:
            raise ValueError("EDM width must be >=2 and divisible by attention heads")


@dataclass(frozen=True)
class EDMConfig:
    sigma_min: float = .002
    sigma_max: float = 80.
    rho: float = 7.
    log_sigma_mean: float = -1.2
    log_sigma_std: float = 1.2
    ema_decay: float = .999

    def __post_init__(self):
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                   and math.isfinite(v) for v in asdict(self).values()):
            raise ValueError("EDM configuration values must be finite numbers")
        if not 0 < self.sigma_min < self.sigma_max:
            raise ValueError("Require 0 < sigma_min < sigma_max")
        if self.rho <= 0 or self.log_sigma_std <= 0 or not 0 <= self.ema_decay < 1:
            raise ValueError("Invalid EDM noise distribution, schedule, or EMA decay")


class RelativePositionBias(nn.Module):
    """Signed key-minus-query offsets; neither spatial axis wraps.

    Tokens are flattened in x-major, then y order, exactly as in the encoder.
    The zero-initialized table allows every pair of tokens to attend globally.
    """
    def __init__(self, regions_x, regions_y, heads):
        super().__init__()
        self.regions_x, self.regions_y = regions_x, regions_y
        self.bias_table = nn.Parameter(torch.zeros(heads, (2*regions_x-1)*(2*regions_y-1)))
        x = torch.arange(regions_x).repeat_interleave(regions_y)
        y = torch.arange(regions_y).repeat(regions_x)
        dx = x[None, :] - x[:, None] + regions_x - 1
        dy = y[None, :] - y[:, None] + regions_y - 1
        self.register_buffer("relative_position_index", dx*(2*regions_y-1)+dy)

    def forward(self):
        return self.bias_table[:, self.relative_position_index]


class _ExplicitNorm(nn.Module):
    """Non-affine LayerNorm using primitives for higher-order guidance gradients."""
    def __init__(self, eps=1e-5):
        super().__init__()
        self.eps = eps

    def forward(self, values):
        centered = values-values.mean(dim=-1, keepdim=True)
        return centered*torch.rsqrt(centered.square().mean(dim=-1, keepdim=True)+self.eps)


class _ConditionalBlock(nn.Module):
    def __init__(self, model_config, architecture_config):
        super().__init__()
        w, heads = architecture_config.width, architecture_config.heads
        self.norm_attention = _ExplicitNorm(model_config.layernorm_eps)
        self.norm_ff = _ExplicitNorm(model_config.layernorm_eps)
        self.attention = Attention(w, heads)
        self.relative_position_bias = RelativePositionBias(
            model_config.regions_x, model_config.regions_y, heads)
        self.ff = nn.Sequential(nn.Linear(w, 4*w), nn.GELU(), nn.Linear(4*w, w))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(w, 6*w))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, hidden, condition):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = (
            self.modulation(condition)[:, None].chunk(6, dim=-1))
        query = self.norm_attention(hidden)*(1+scale_a)+shift_a
        hidden = hidden+gate_a*self.attention(
            query, query, bias=self.relative_position_bias()[None])
        return hidden+gate_f*self.ff(self.norm_ff(hidden)*(1+scale_f)+shift_f)


class LatentBackbone(nn.Module):
    """Global self-attention over the spatial latent with learned relative biases."""
    def __init__(self, model_config, architecture_config):
        super().__init__()
        self.model_config, self.architecture_config = model_config, architecture_config
        w = architecture_config.width
        self.input_projection = nn.Linear(model_config.latent_dim, w)
        # These centers match SpatialDecoder, including endpoints in its input raster.
        x = (torch.arange(model_config.regions_x)*2*model_config.patch_x
             +(2*model_config.patch_x-1)/2)/(model_config.grid_x-1)
        y = (torch.arange(model_config.regions_y)*2*model_config.patch_y
             +(2*model_config.patch_y-1)/2)/(model_config.grid_y-1)
        xx, yy = torch.meshgrid(x, y, indexing="ij")
        self.register_buffer("centers", torch.stack((xx, yy), dim=-1).flatten(0, 1))
        self.position_projection = nn.Linear(2+4*architecture_config.position_frequencies, w)
        frequencies = torch.exp(-math.log(10000)*torch.arange(w//2)/max(w//2-1, 1))
        self.register_buffer("noise_frequencies", frequencies)
        self.noise_mlp = nn.Sequential(nn.Linear(2*(w//2), w), nn.SiLU(), nn.Linear(w, w))
        self.blocks = nn.ModuleList([_ConditionalBlock(model_config, architecture_config)
                                     for _ in range(architecture_config.depth)])
        self.final_norm = _ExplicitNorm(model_config.layernorm_eps)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(w, 2*w))
        self.output_projection = nn.Linear(w, model_config.latent_dim)
        nn.init.zeros_(self.final_modulation[-1].weight)
        nn.init.zeros_(self.final_modulation[-1].bias)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, latent, noise_embedding, equation):
        phase = noise_embedding[:, None]*self.noise_frequencies[None]
        condition = (self.noise_mlp(torch.cat((phase.cos(), phase.sin()), dim=-1))
                     + equation)
        hidden = self.input_projection(latent.flatten(1, 2))
        hidden = hidden+self.position_projection(position_features(
            self.centers, self.architecture_config.position_frequencies))[None]
        for block in self.blocks:
            hidden = block(hidden, condition)
        shift, scale = self.final_modulation(condition)[:, None].chunk(2, dim=-1)
        return self.output_projection(self.final_norm(hidden)*(1+scale)+shift).reshape_as(latent)


class EDM(nn.Module):
    """Preconditioned denoiser in the standardized latent coordinates."""
    def __init__(self, model_config: ModelConfig, architecture_config=None, edm_config=None):
        super().__init__()
        self.model_config = model_config
        self.architecture_config = architecture_config or EDMArchitectureConfig()
        self.config = edm_config or EDMConfig()
        self.register_buffer("sigma_data", torch.tensor(1.))
        self.backbone = LatentBackbone(model_config, self.architecture_config)

        self.equation_encoder = EquationEncoder(self.architecture_config.width)

    def _check_inputs(self, latent, coefficients):
        if latent.ndim != 4 or tuple(latent.shape[1:]) != self.model_config.latent_shape or latent.shape[0] < 1:
            raise ValueError(f"Expected nonempty latent batch (B,{self.model_config.latent_shape})")
        if coefficients.shape != (latent.shape[0], len(COEFFICIENT_NAMES)):
            raise ValueError("Expected seven physical coefficients per latent")
        if not latent.is_floating_point() or not coefficients.is_floating_point():
            raise ValueError("Latents and coefficients must be floating-point tensors")
        if not torch.isfinite(latent).all() or not torch.isfinite(coefficients).all():
            raise ValueError("Latents and physical PDE coefficients must be finite")

    def prepare_equation(self, coefficients):
        """With fixed weights an inference caller can compute this once per known equation."""
        if not coefficients.is_floating_point():
            raise ValueError("Expected floating physical coefficients")
        return self.equation_encoder(coefficients.to(self.equation_encoder.positions))

    def forward(self, noisy, sigma, coefficients):
        self._check_inputs(noisy, coefficients)
        return self.denoise_prepared(noisy, sigma, self.prepare_equation(coefficients))

    def denoise_prepared(self, noisy, sigma, equation_vector):
        """Denoise using the EDM's own prepared Polish vector, retaining noisy-latent gradients."""
        if (noisy.ndim != 4 or tuple(noisy.shape[1:]) != self.model_config.latent_shape
                or noisy.shape[0] < 1 or not noisy.is_floating_point()
                or equation_vector.shape != (noisy.shape[0], self.architecture_config.width)
                or equation_vector.device != noisy.device or equation_vector.dtype != noisy.dtype):
            raise ValueError("Expected matching latent and Polish equation batches")
        sigma = torch.as_tensor(sigma, dtype=noisy.dtype, device=noisy.device).reshape(-1)
        if sigma.numel() == 1:
            sigma = sigma.expand(noisy.shape[0])
        if sigma.numel() != noisy.shape[0] or (sigma <= 0).any() or not torch.isfinite(sigma).all():
            raise ValueError("Expected a positive finite sigma for each sample")
        denominator = 1 + sigma.square()
        shape = (-1, 1, 1, 1)
        skip = denominator.reciprocal().reshape(shape)
        output = (sigma / denominator.sqrt()).reshape(shape)
        scaled = denominator.rsqrt().reshape(shape) * noisy
        return skip * noisy + output * self.backbone(
            scaled, sigma.log() / 4, equation_vector)


    def loss_per_sample(self, clean, coefficients, generator=None):
        """Unclipped lognormal EDM noise; generator must match clean.device."""
        self._check_inputs(clean, coefficients)
        random_sigma = torch.randn(clean.shape[0], device=clean.device, dtype=clean.dtype,
                                   generator=generator)
        sigma = (self.config.log_sigma_mean+self.config.log_sigma_std*random_sigma).exp()
        noise = torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=generator)
        denoised = self(clean+sigma[:, None, None, None]*noise, sigma, coefficients)
        weight = (sigma.square()+1)/sigma.square()
        return weight*(denoised-clean).square().flatten(1).mean(dim=1)

    def loss(self, clean, coefficients, generator=None):
        return self.loss_per_sample(clean, coefficients, generator=generator).mean()


@torch.no_grad()
def update_ema(ema, model, decay=None):
    decay = model.config.ema_decay if decay is None else decay
    if not math.isfinite(decay) or not 0 <= decay < 1:
        raise ValueError("EMA decay must be finite in [0,1)")
    targets, sources = dict(ema.named_parameters()), dict(model.named_parameters())
    target_buffers, source_buffers = dict(ema.named_buffers()), dict(model.named_buffers())
    if targets.keys() != sources.keys() or target_buffers.keys() != source_buffers.keys():
        raise ValueError("EMA and source model architectures differ")
    for name, target in targets.items():
        target.lerp_(sources[name], 1-decay)
    for name, target in target_buffers.items():
        target.copy_(source_buffers[name])


def make_ema(model):
    return deepcopy(model).eval().requires_grad_(False)
