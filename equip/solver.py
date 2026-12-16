"""Sparse reconstruction from physical measurements of either u or f."""
from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files
import json
import math
from pathlib import Path
from typing import Optional

import torch
import yaml

from .data.normalization import StandardizedAE
from .inference.guidance import PublicBatch
from .inference.sampler import decode_grid, sample
from .models.autoencoder import Autoencoder, helmholtz_rows
from .models.config import COEFFICIENT_NAMES, FAMILIES, ModelConfig
from .models.diffusion import EDM, EDMArchitectureConfig, EDMConfig


@dataclass(frozen=True)
class Reconstruction:
    axis: torch.Tensor
    u: torch.Tensor
    f: torch.Tensor
    u_after_diffusion: Optional[torch.Tensor]
    f_after_diffusion: Optional[torch.Tensor]


def _recipe(task, family, overrides, quick_check):
    source = files("configs").joinpath(task + ".yaml")
    recipe = yaml.safe_load(source.read_text(encoding="utf-8"))
    guide = recipe["guidance"]
    weights = guide.pop("family_overrides", {})
    guide["pde_weight"] = weights.get(family, guide["pde_weight"])
    if overrides is not None:
        for section, updates in overrides.items():
            if section not in recipe or not isinstance(updates, dict) or set(updates) - recipe[section].keys():
                raise ValueError(f"Unknown settings for {section}")
            recipe[section].update(updates)
    for section in recipe.values():
        for key, value in section.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Invalid option {key}")
            if key in ("steps", "pde_points", "updates_per_step", "updates", "chunk_size") and type(value) != int:
                raise ValueError(f"{key} must be an integer")
            if value < 0 or (value == 0 and key not in ("pde_weight", "updates")):
                raise ValueError(f"Invalid option {key}")
    if recipe["diffusion"]["steps"] < 2:
        raise ValueError("At least two positive noise levels are required")
    if quick_check:
        recipe["diffusion"]["steps"] = 2
        guide.update(updates_per_step=1, pde_points=8)
        recipe["refinement"].update(updates=1, pde_points=8)
    return recipe


def _verified_file(directory, name, manifest):
    path = directory / name
    if sha256(path.read_bytes()).hexdigest() != manifest["sha256"][name]:
        raise ValueError(f"Checksum mismatch for {name}")
    return path


class EQUIP:
    """A fixed autoencoder and its equation-conditioned EMA denoiser."""

    def __init__(self, ae, edm, scales, manifest):
        self.ae, self.edm = ae, edm
        self.device = ae.mean.device
        self.scales = scales
        self.manifest = manifest

    @classmethod
    def from_pretrained(cls, folder="pretrained", device=None):
        directory = Path(folder)
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if (manifest["format_version"] != 1 or tuple(manifest["coefficients"]) != COEFFICIENT_NAMES
                or tuple(manifest["families"]) != FAMILIES):
            raise ValueError("Incompatible model bundle")
        norm_path = _verified_file(directory, "normalization.json", manifest)
        norm = json.loads(norm_path.read_text(encoding="utf-8"))
        cfg = ModelConfig(**manifest["model_config"])
        with torch.random.fork_rng(devices=[]):
            network = Autoencoder(cfg)
            edm = EDM(cfg, EDMArchitectureConfig(**manifest["architecture_config"]),
                      EDMConfig(**manifest["edm_config"]))
            for model, name in ((network, "autoencoder.pt"), (edm, "diffusion.pt")):
                weights = torch.load(_verified_file(directory, name, manifest),
                                     map_location="cpu", weights_only=True)
                model.load_state_dict(weights, strict=True)
            ae = StandardizedAE(network, torch.tensor(norm["latent_mean"], dtype=torch.float32),
                                torch.tensor(norm["latent_std"], dtype=torch.float32))
        scales = torch.tensor(norm["field_scales"], dtype=torch.float32)
        if scales.shape != (len(FAMILIES), 2) or not torch.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError("Invalid training field scales")
        return cls(ae.to(device).eval().requires_grad_(False),
                   edm.to(device).eval().requires_grad_(False),
                   dict(zip(FAMILIES, norm["field_scales"])), manifest)

    def reconstruct(self, *, family, task, coefficients, coordinates, measurements,
                    resolution=256, seeds=None, quick_check=False, config=None, return_guided=True):
        """Pass xy[M,2], values[M] and seven physical coefficients, optionally batched.

        A single input returns [resolution,resolution] fields. A batch retains its
        leading dimension. All measurements and outputs are in physical units.
        Set return_guided=False for final-only delivery during timing.
        """
        if task not in ("forward", "inverse") or family not in FAMILIES:
            raise ValueError("Unknown task or family")
        if type(resolution) != int or resolution < 2:
            raise ValueError("Resolution must be an integer of at least two")

        def tensor(data):
            return torch.as_tensor(data, device=self.device, dtype=torch.float32).detach()

        xy, values, coeff = map(tensor, (coordinates, measurements, coefficients))
        single = xy.ndim == 2
        if single:
            xy, values = xy.unsqueeze(0), values.unsqueeze(0)
        if xy.ndim != 3:
            raise ValueError("Expected coordinates of shape [M,2] or [B,M,2]")
        count = xy.shape[0]
        if coeff.ndim == 1:
            coeff = coeff.unsqueeze(0).expand(count, -1)
        if coeff.shape != (count, len(COEFFICIENT_NAMES)):
            raise ValueError("Expected [ax, ay, bx, by, c, d, beta] for each case")
        if (coeff[:, :2] <= 0).any():
            raise ValueError("Diffusion coefficients must be positive")
        helmholtz_rows(coeff, torch.full((count,), FAMILIES.index(family), device=self.device))
        if seeds is None:
            seeds = list(range(count))
        if isinstance(seeds, int):
            seeds = [seeds]
        scales = tensor(self.scales[family]).expand(count, -1)
        batch = PublicBatch(coeff, scales, xy, values, int(task == "forward"), seeds)
        settings = _recipe(task, family, config, quick_check)
        guided, refined = sample(self.ae, self.edm, batch, settings)
        axis, final = decode_grid(self.ae, refined, batch, resolution)
        if not torch.isfinite(final).all():
            raise FloatingPointError("Nonfinite decoded field")
        if single:
            final = final[0]
        u0 = f0 = None
        if return_guided:
            _, start = decode_grid(self.ae, guided, batch, resolution)
            if not torch.isfinite(start).all():
                raise FloatingPointError("Nonfinite guided field")
            u0, f0 = (start[0] if single else start).unbind(dim=-3)
        return Reconstruction(axis, *final.unbind(dim=-3), u0, f0)
