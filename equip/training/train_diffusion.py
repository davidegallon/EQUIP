"""Train the conditional EDM on coordinate-standardized latent fields."""
from dataclasses import asdict
import json

import h5py
import numpy as np
import torch

from equip.data.dataset import LatentDataset, validation_rows
from equip.models.config import COEFFICIENT_NAMES, ModelConfig
from equip.models.diffusion import EDM, EDMArchitectureConfig, EDMConfig
from .losses import DiffusionLoss
from .utils import arguments, fit, training_session


@torch.no_grad()
def validate(model, device, dataset, seed):
    """Fixed per-record noise draws with equal weight for each PDE family."""
    per_family = [[] for _ in range(6)]
    for i in range(len(dataset)):
        item = dataset[i]
        rng = torch.Generator(device=device).manual_seed((seed + 1000003 * item["row"]) % (2**63 - 1))
        clean = torch.as_tensor(item["clean"][None], device=device)
        coeff = torch.as_tensor(item["coefficients"][None], device=device)
        value = model.loss_per_sample(clean, coeff, generator=rng)
        per_family[item["family"]].append(value.item())
    means = [float(np.mean(group)) for group in per_family]
    return dict(score=float(np.mean(means)), by_family=means)


def main():
    args, config = arguments("diffusion")
    cfg = config["training"]
    arch = EDMArchitectureConfig(**config["architecture_config"])
    edm = EDMConfig(**config["edm_config"])
    with training_session(args, cfg["seed"]) as session:
        with h5py.File(args.data, "r") as h:
            if not h.attrs.get("finalized", False) or h.attrs["smoke"] != args.smoke:
                raise ValueError("Require a completed latent cache with the chosen data mode")
            mc = ModelConfig(**json.loads(h.attrs["model_config"]))
            mean, std = h["latent_mean"][:], h["latent_std"][:]
            split = h["split"][:]
            if (not np.isin(split, (0, 1)).all() or not np.isfinite(std).all() or not np.isfinite(mean).all()
                    or np.any(std <= 0) or not (mean.shape == std.shape == tuple(mc.latent_shape))
                    or h["coefficients"].shape != (len(split), len(COEFFICIENT_NAMES))
                    or tuple(json.loads(h.attrs["coefficient_names"])) != COEFFICIENT_NAMES
                    or h["latents"].shape != (len(split), *mc.latent_shape)):
                raise ValueError("Invalid latent layout, split or coordinate statistics")
            pool = np.flatnonzero(split == 1)
            selected = validation_rows(h["family_id"][:][pool], h["fixed"][:][pool],
                                       cfg["validation_per_family"], cfg["validation_seed"])
            metadata = dict(dataset_identity=str(h.attrs["dataset_identity"]), model_config=asdict(mc),
                            architecture_config=asdict(arch), edm_config=asdict(edm), field_scales=h["scales"][:].tolist(),
                            autoencoder_sha256=str(h.attrs["autoencoder_sha256"]), autoencoder_epoch=int(h.attrs["autoencoder_epoch"]),
                            latent_mean=torch.from_numpy(mean), latent_std=torch.from_numpy(std), ema=True,
                            smoke=args.smoke, training=cfg)
        train = LatentDataset(args.data, np.flatnonzero(split == 0), mean, std)
        valid = LatentDataset(args.data, pool[selected], mean, std)
        objective = DiffusionLoss(EDM(mc, arch, edm))
        fit(args, config, session, objective, train,
            lambda model, device: validate(model, device, valid, cfg["validation_seed"]), metadata, use_ema=True)
        valid.close()


if __name__ == "__main__":
    main()
