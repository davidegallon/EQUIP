"""Joint field autoencoder with a shared learned embedding and pointwise queries."""
from dataclasses import dataclass

import torch
from torch import nn

from .config import COEFFICIENT_NAMES, ModelConfig
from .attention import CrossBlock, ExplicitLayerNorm, SelfBlock
from .embeddings import NonperiodicRBFEmbedding, position_features


class SharedCondition(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.vector = nn.Parameter(torch.zeros(width))

    def forward(self, coefficients):
        if coefficients.ndim != 2 or coefficients.shape[1] != len(COEFFICIENT_NAMES):
            raise ValueError("Expected a batch of stationary coefficient rows")
        return self.vector.expand(coefficients.shape[0], -1)

class SpatialEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        # Padding is zero, never circular. Coordinates help identify boundaries.
        self.stem = nn.Sequential(
            nn.Conv2d(4, config.stem_hidden, kernel_size=3, padding=1), nn.GELU(),
            nn.Conv2d(config.stem_hidden, config.stem_hidden, kernel_size=3, padding=1),
            nn.GELU())
        self.patch_embed = nn.Conv2d(config.stem_hidden, config.width,
                                    kernel_size=(config.patch_x, config.patch_y),
                                    stride=(config.patch_x, config.patch_y))
        self.raw_patch_embed = nn.Conv2d(2, config.width,
                                        kernel_size=(config.patch_x, config.patch_y),
                                        stride=(config.patch_x, config.patch_y))
        x = torch.linspace(0., 1., config.grid_x)
        y = torch.linspace(0., 1., config.grid_y)
        xx, yy = torch.meshgrid(x, y, indexing="ij")
        self.register_buffer("grid_coords", torch.stack((xx, yy), dim=0).unsqueeze(0))
        px = (torch.arange(2 * config.regions_x) * config.patch_x
              + (config.patch_x - 1) / 2) / (config.grid_x - 1)
        py = (torch.arange(2 * config.regions_y) * config.patch_y
              + (config.patch_y - 1) / 2) / (config.grid_y - 1)
        pxx, pyy = torch.meshgrid(px, py, indexing="ij")
        self.register_buffer("patch_centers", torch.stack((pxx, pyy), dim=-1).flatten(0, 1))
        self.position = nn.Linear(2 + 4 * config.position_frequencies, config.width)
        self.blocks = nn.ModuleList([SelfBlock(config, expansion=4)
                                     for _ in range(config.encoder_depth)])
        self.merge_norm = ExplicitLayerNorm(4 * config.width, config.layernorm_eps)
        self.merge = nn.Linear(4 * config.width, config.width)
        self.region_block = SelfBlock(config)
        self.latent_projection = nn.Linear(config.width, config.latent_dim)

    def forward(self, fields, condition):
        c = self.config
        if fields.ndim != 4 or tuple(fields.shape[1:]) != (2, c.grid_x, c.grid_y):
            raise ValueError("Encoder expects normalized fields (B,2,configured_X,configured_Y)")
        coords = self.grid_coords.expand(fields.shape[0], -1, -1, -1)
        features = self.stem(torch.cat((fields, coords), dim=1))
        patches = self.patch_embed(features) + self.raw_patch_embed(fields)
        tokens = patches.flatten(2).transpose(1, 2)
        tokens = tokens + condition[:, None] + self.position(
            position_features(self.patch_centers, c.position_frequencies))[None]
        for block in self.blocks:
            tokens = block(tokens)
        # Exactly one 2x2 merge; concatenation order: (x0,y0),(x0,y1),(x1,y0),(x1,y1).
        grouped = (tokens.reshape(fields.shape[0], c.regions_x, 2, c.regions_y, 2, c.width)
                   .permute(0, 1, 3, 2, 4, 5).reshape(fields.shape[0], c.latent_tokens, 4*c.width))
        regions = self.region_block(self.merge(self.merge_norm(grouped)))
        return self.latent_projection(regions).reshape(fields.shape[0], *c.latent_shape)


class SpatialDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        # Centers agree with the ancestry of each merged encoder region.
        x = (torch.arange(config.regions_x) * 2 * config.patch_x
             + (2 * config.patch_x - 1) / 2) / (config.grid_x - 1)
        y = (torch.arange(config.regions_y) * 2 * config.patch_y
             + (2 * config.patch_y - 1) / 2) / (config.grid_y - 1)
        xx, yy = torch.meshgrid(x, y, indexing="ij")
        self.register_buffer("centers", torch.stack((xx, yy), dim=-1).flatten(0, 1))
        self.latent_projection = nn.Linear(config.latent_dim, config.width)
        self.position = nn.Linear(2 + 4 * config.position_frequencies, config.width)
        self.context_blocks = nn.ModuleList([SelfBlock(config)
                                             for _ in range(config.decoder_self_depth)])
        self.coordinate_embedding = NonperiodicRBFEmbedding(config)
        self.query_position = nn.Linear(2 + 4 * config.position_frequencies, config.width)
        self.cross_blocks = nn.ModuleList([CrossBlock(config)
                                           for _ in range(config.decoder_cross_depth)])
        self.output_norm = ExplicitLayerNorm(config.width, config.layernorm_eps)
        self.output = nn.Linear(config.width, 2)

    def prepare_context(self, z, condition):
        if z.ndim != 4 or tuple(z.shape[1:]) != self.config.latent_shape:
            raise ValueError("Expected latent (B,Rx,Ry,C) for this model configuration")
        context = self.latent_projection(z.flatten(1, 2)) + condition[:, None]
        context = context + self.position(position_features(
            self.centers, self.config.position_frequencies))[None]
        for block in self.context_blocks:
            context = block(context)
        return context

    def decode_context(self, context, coords):
        if (context.ndim != 3 or context.shape[1:] != (self.config.latent_tokens, self.config.width)
                or coords.ndim != 3 or coords.shape[0] != context.shape[0] or coords.shape[-1] != 2):
            raise ValueError("Expected prepared (B,latent_tokens,width) and queries (B,Q,2)")
        query = self.coordinate_embedding(coords) + self.query_position(
            position_features(coords, self.config.position_frequencies))
        for block in self.cross_blocks:
            query = block(query, context, coords, self.centers)
        raw = self.output(self.output_norm(query))
        x, y = coords.unbind(dim=-1)
        boundary = 16 * x * (1 - x) * y * (1 - y)
        return torch.stack((boundary * raw[..., 0], raw[..., 1]), dim=-1)

    def forward(self, z, coords, condition):
        return self.decode_context(self.prepare_context(z, condition), coords)


@dataclass(frozen=True)
class PreparedContext:
    tokens: torch.Tensor
    helmholtz: torch.Tensor

    def __post_init__(self):
        if (self.tokens.ndim != 3 or self.helmholtz.dtype != torch.bool
                or self.helmholtz.shape != (self.tokens.shape[0],)
                or self.helmholtz.device != self.tokens.device):
            raise ValueError("Prepared context needs tokens (B,K,W) and a same-device Boolean Helmholtz flag (B)")

    def detach(self):
        return PreparedContext(self.tokens.detach(), self.helmholtz.detach())

    def to(self, *args, **kwargs):
        tokens = self.tokens.to(*args, **kwargs)
        return PreparedContext(tokens, self.helmholtz.to(device=tokens.device))


def helmholtz_rows(coefficients, family=None):
    """Identify the pure linear Helmholtz operator in the declared six families.

    A negative linear reaction alone is insufficient: negative-c nonlinear
    reactions must retain their original forcing boundary representation.
    If available, known family IDs provide an additional consistency check.
    """
    if coefficients.ndim != 2 or coefficients.shape[-1] != len(COEFFICIENT_NAMES):
        raise ValueError("Physical coefficients must have shape (B,7)")
    selected = ((coefficients[:, :2] > 0).all(dim=1)
                & (coefficients[:, 4] < 0)
                & (coefficients[:, 2:4] == 0).all(dim=1)
                & (coefficients[:, 5:] == 0).all(dim=1))
    if family is not None:
        family = torch.as_tensor(family, device=coefficients.device)
        if family.shape != selected.shape or not torch.equal(selected, family == 1):
            raise ValueError("Known Helmholtz family IDs disagree with the pure linear PDE structure")
    return selected.detach()


def apply_forcing_edge_convention(prediction, coords, helmholtz):
    """Zero f only at x/y exactly 0 or 1 for the declared Helmholtz rows.

    Interior values, u everywhere and all interior coordinate derivatives are
    unchanged. No tolerance band is used: nearby interior points stay physical.
    """
    if prediction.shape != coords.shape or prediction.ndim != 3 or prediction.shape[-1] != 2:
        raise ValueError("Predictions and coordinates must have matching (B,Q,2) shapes")
    if helmholtz.shape != (prediction.shape[0],) or helmholtz.dtype != torch.bool:
        raise ValueError("Helmholtz flags must be Boolean (B)")
    edge = ((coords == 0) | (coords == 1)).any(dim=-1)
    force_zero = helmholtz[:, None] & edge
    forcing = torch.where(force_zero, torch.zeros_like(prediction[..., 1]), prediction[..., 1])
    return torch.stack((prediction[..., 0], forcing), dim=-1)


class Autoencoder(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.condition = SharedCondition(config.width)
        self.encoder = SpatialEncoder(config)
        self.decoder = SpatialDecoder(config)

    def encode(self, fields, coefficients):
        if fields.shape[0] != coefficients.shape[0]:
            raise ValueError("Field and coefficient batches must match")
        return self.encoder(fields, self.condition(coefficients))

    def prepare_context_from_condition(self, z, condition, coefficients, family=None):
        if z.shape[0] != coefficients.shape[0] or condition.shape[0] != z.shape[0]:
            raise ValueError("Latent, conditioning and physical coefficient batches must match")
        flags = helmholtz_rows(coefficients, family)
        return PreparedContext(self.decoder.prepare_context(z, condition), flags)

    def prepare_context(self, z, coefficients, family=None):
        return self.prepare_context_from_condition(z, self.condition(coefficients), coefficients, family)

    def decode_context(self, context, coords):
        if not isinstance(context, PreparedContext):
            raise TypeError("Expected a PreparedContext with the Helmholtz edge mask")
        raw = self.decoder.decode_context(context.tokens, coords)
        return apply_forcing_edge_convention(raw, coords, context.helmholtz)

    def decode(self, z, coords, coefficients):
        return self.decode_context(self.prepare_context(z, coefficients), coords)

    def forward(self, fields, coefficients, coords):
        condition = self.condition(coefficients)
        latent = self.encoder(fields, condition)
        return self.decode_context(self.prepare_context_from_condition(latent, condition, coefficients), coords)
