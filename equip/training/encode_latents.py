"""Encode training and validation rows with the same frozen autoencoder."""
import argparse
import json
import os
from pathlib import Path

from filelock import FileLock
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from equip.data.dataset import FieldDataset, field_info
from equip.models.autoencoder import Autoencoder
from equip.models.config import COEFFICIENT_NAMES, ModelConfig
from .utils import sha256


def coordinate_statistics(latents, train_rows):
    """Parallel variance merge in float64. Accumulate only training coordinates."""
    count = 0
    mean = np.zeros(latents.shape[1:], dtype=np.float64)
    squared = np.zeros_like(mean)
    for begin in range(0, len(train_rows), 512):
        values = latents[train_rows[begin:begin + 512]].astype(np.float64)
        local_mean = values.mean(0)
        delta = local_mean - mean
        n = len(values)
        squared += ((values - local_mean)**2).sum(0) + delta**2 * (count * n / (count + n))
        mean += delta * (n / (count + n))
        count += n
    if count < 2:
        raise ValueError("Computing a sample standard deviation requires two or more training records")
    std = np.sqrt(squared / (count - 1)) + 1e-6
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise FloatingPointError("Nonfinite latent normalization")
    return mean.astype(np.float32), std.astype(np.float32)


@torch.no_grad()
def encode(args):
    with args.checkpoint.open("rb") as stream:
        identity = sha256(stream)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
    info = field_info(args.data)
    if (checkpoint["dataset_identity"] != info["identity"] or info["smoke"] != args.smoke
            or checkpoint["smoke"] != args.smoke or not np.array_equal(checkpoint["field_scales"], info["scales"])):
        raise ValueError("AE checkpoint, scales, data type or physical dataset identity differ")
    model_config = ModelConfig(**checkpoint["model_config"])
    model = Autoencoder(model_config)
    model.load_state_dict(checkpoint["weights"])
    model.to(args.device).eval().requires_grad_(False)
    rows = np.flatnonzero(info["split"] != 2)
    temp = args.output.with_suffix(".building.h5")
    if args.output.exists():
        with h5py.File(args.output, "r") as h:
            if (h.attrs.get("finalized", False) and h.attrs.get("autoencoder_sha256") == identity
                    and h.attrs.get("dataset_identity") == info["identity"]):
                print(f"Using completed latents in {args.output}")
                return
        raise FileExistsError("Choose a separate output for a different latent cache")
    new_file = not temp.exists()
    with h5py.File(temp, "x" if new_file else "r+") as h:
        if new_file:
            h.attrs.update(dataset_identity=info["identity"], autoencoder_sha256=identity,
                           model_config=json.dumps(checkpoint["model_config"]), autoencoder_epoch=checkpoint["epoch"],
                           smoke=args.smoke, finalized=False)
            h.create_dataset("latents", shape=(len(rows), *model_config.latent_shape), dtype="f4")
            h.attrs["coefficient_names"] = json.dumps(COEFFICIENT_NAMES)
            h.create_dataset("coefficients", shape=(len(rows), len(COEFFICIENT_NAMES)), dtype="f4")
            h["row"] = rows
            h["split"] = info["split"][rows]
            h["family_id"] = info["family"][rows]
            h["fixed"] = info["fixed"][rows]
            h["scales"] = info["scales"]
            h.attrs["cursor"] = 0
        if (h.attrs.get("autoencoder_sha256") != identity or h.attrs.get("dataset_identity") != info["identity"]
                or "cursor" not in h.attrs
                or not np.array_equal(h["row"][:], rows)):
            raise ValueError("Partial latent cache uses a different model, dataset or split")
        start = int(h.attrs["cursor"])
        if not 0 <= start <= len(rows):
            raise ValueError("Invalid cache cursor")
        data = FieldDataset(args.data, info, rows[start:], 0)
        for batch in DataLoader(data, batch_size=args.batch_size, num_workers=args.workers):
            coeff = batch["coefficients"]
            z = model.encode(batch["fields"].to(args.device), coeff.to(args.device))
            if not torch.isfinite(z).all():
                raise FloatingPointError(f"Nonfinite latent near index {start}")
            end = start + len(coeff)
            h["latents"][start:end] = z.cpu().numpy()
            h["coefficients"][start:end] = coeff.numpy()
            h.flush()
            h.attrs.modify("cursor", end)
            if end // 5000 > start // 5000 or end == len(rows):
                print(f"Encoded {end}/{len(rows)}", flush=True)
            start = end
        data.close()
        mean, std = coordinate_statistics(h["latents"], np.flatnonzero(h["split"][:] == 0))
        for name, value in (("latent_mean", mean), ("latent_std", std)):
            h.require_dataset(name, shape=value.shape, dtype=value.dtype)[:] = value
        h.attrs.modify("finalized", True)
    os.replace(temp, args.output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/stationary.h5"))
    p.add_argument("--checkpoint", type=Path, default=Path("runs/autoencoder/best.pt"))
    p.add_argument("--output", type=Path, default=Path("runs/latents.h5"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output) + ".lock", timeout=0):
        encode(args)


if __name__ == "__main__":
    main()
