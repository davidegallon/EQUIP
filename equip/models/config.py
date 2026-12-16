"""Joint field model dimensions and physical coefficient order."""
from dataclasses import asdict, dataclass, fields
import math

from configs import COEFFICIENT_NAMES, FAMILIES


@dataclass(frozen=True)
class ModelConfig:
    grid_x: int = 256
    grid_y: int = 256
    patch_x: int = 8
    patch_y: int = 8
    regions_x: int = 16
    regions_y: int = 16
    latent_dim: int = 32
    width: int = 160
    heads: int = 8
    encoder_depth: int = 4
    stem_hidden: int = 32
    decoder_self_depth: int = 1
    decoder_cross_depth: int = 2
    decoder_grid_x: int = 64
    decoder_grid_y: int = 64
    bandwidth_x_cells: float = 1.0
    bandwidth_y_cells: float = 1.0
    position_frequencies: int = 6
    layernorm_eps: float = 1e-5

    def __post_init__(self):
        real_fields = {"bandwidth_x_cells", "bandwidth_y_cells", "layernorm_eps"}
        for item in fields(self):
            value = getattr(self, item.name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{item.name} must be a positive finite number")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{item.name} must be positive and finite")
            if item.name not in real_fields and not isinstance(value, int):
                raise ValueError(f"{item.name} must be an integer")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")
        if self.grid_x != 2 * self.patch_x * self.regions_x:
            raise ValueError("grid_x must equal 2 * patch_x * regions_x")
        if self.grid_y != 2 * self.patch_y * self.regions_y:
            raise ValueError("grid_y must equal 2 * patch_y * regions_y")
        if min(self.decoder_grid_x, self.decoder_grid_y) < 2:
            raise ValueError("Each decoder coordinate grid needs at least two centers")

    @property
    def latent_shape(self):
        return self.regions_x, self.regions_y, self.latent_dim

    @property
    def latent_tokens(self):
        return self.regions_x * self.regions_y

    @property
    def latent_values(self):
        return self.latent_tokens * self.latent_dim

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, payload):
        return cls(**payload)

    @classmethod
    def tiny(cls):
        """Small CPU checks; deliberately not a production configuration."""
        return cls(grid_x=16, grid_y=16, patch_x=2, patch_y=2,
                   regions_x=4, regions_y=4, latent_dim=8, width=16,
                   heads=2, encoder_depth=1, stem_hidden=8,
                   decoder_self_depth=1, decoder_cross_depth=1,
                   decoder_grid_x=8, decoder_grid_y=8,
                   position_frequencies=3)
