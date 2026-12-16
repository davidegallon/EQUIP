"""Evaluate the frozen autoencoder on the validation split and print Table 6."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from configs import COEFFICIENT_NAMES, FAMILIES
from equip.data.dataset import fd_denominators, field_info
from equip.models.autoencoder import Autoencoder
from equip.models.config import ModelConfig
from equip.training.train_autoencoder import format_validation, validate, validation_dataset
from equip.training.utils import sha256
from .metrics import save


def load_model(path, device):
    """Read either an exported inference folder or a selected AE training checkpoint."""
    if path.is_dir():
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if (manifest["format_version"] != 1 or tuple(manifest["families"]) != FAMILIES
                or tuple(manifest["coefficients"]) != COEFFICIENT_NAMES):
            raise ValueError("Incompatible checkpoint metadata")
        for filename in ("autoencoder.pt", "normalization.json"):
            with (path / filename).open("rb") as stream:
                if sha256(stream) != manifest["sha256"][filename]:
                    raise ValueError(f"Checksum mismatch for {filename}")
        norm = json.loads((path / "normalization.json").read_text(encoding="utf-8"))
        weights = torch.load(path / "autoencoder.pt", map_location="cpu", weights_only=True)
        training = None
        config = manifest["model_config"]
        scales = norm["field_scales"]
        metadata = dict(epoch=manifest["autoencoder_epoch"],
                        checkpoint_sha256=manifest["sha256"]["autoencoder.pt"])
    else:
        with path.open("rb") as stream:
            checksum = sha256(stream)
            state = torch.load(stream, map_location="cpu", weights_only=True)
        training = state.get("training")
        weights, scales, config = state["weights"], state["field_scales"], state["model_config"]
        metadata = dict(epoch=state["epoch"], checkpoint_sha256=checksum)
    model = Autoencoder(ModelConfig(**config))
    model.load_state_dict(weights, strict=True)
    scales = np.asarray(scales, dtype=np.float64)
    if scales.shape != (len(FAMILIES), 2) or not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Invalid training field scales")
    return model.eval().requires_grad_(False).to(device), scales, metadata, training


def evaluate(args):
    info = field_info(args.data)
    device = torch.device(args.device)
    model, scales, metadata, training = load_model(args.checkpoint, device)
    if (model.config.grid_x, model.config.grid_y) != (len(info["axis"]),) * 2:
        raise ValueError("The autoencoder and validation grids must agree")
    # The encoder and decoder always use the physical units learned during training.
    info["scales"] = scales
    config = args.config or Path("configs/autoencoder.yaml")
    cfg = (training if training and args.config is None else
           yaml.safe_load(config.read_text(encoding="utf-8"))["training"])
    if not 0 < cfg["validation_derivative_points"] <= cfg["validation_queries"]:
        raise ValueError("Choose a positive AD probe count within the field probe count")
    cache = args.fd_cache or args.output / f"fd_energy_{info['identity']}.npz"
    denoms = fd_denominators(args.data, info, cfg["fd_floor_fraction"], cache)
    dataset = validation_dataset(args.data, info, cfg, denoms, full=not args.monitor)
    try:
        result = validate(model, device, dataset, cfg)
    finally:
        dataset.close()
    scope = "monitor" if args.monitor else "full"
    report = dict(kind="autoencoder", split="validation", scope=scope,
                  evaluation_dataset_identity=info["identity"],
                  smoke=bool(info["smoke"]), grid=len(info["axis"]), units="ratio",
                  cohort_seed=cfg["seed"] + 701, field_points=cfg["validation_queries"],
                  ad_points=cfg["validation_derivative_points"], fd_floor_fraction=cfg["fd_floor_fraction"],
                  **metadata, **result)
    name = f"ae_{metadata['epoch']}_{scope}_{metadata['checkpoint_sha256'][:12]}_{info['identity'][:12]}"
    table = format_validation(result)
    print(table, flush=True)
    save(args.output / (name + ".json"), report)
    (args.output / (name + ".md")).write_text(
        f"# Autoencoder validation, epoch {metadata['epoch']}\n\n"
        f"Validation archive `{info['identity']}`  \n"
        f"Selection `{scope}`\n\n{table}\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/stationary.h5"))
    parser.add_argument("--checkpoint", type=Path, default=Path("pretrained"),
                        help="Exported folder or autoencoder best.pt or epoch_*.pt")
    parser.add_argument("--config", type=Path, help="Override the checkpoint validation settings")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("results/autoencoder"))
    parser.add_argument("--fd-cache", type=Path, help="Reuse a training run's fd_energy.npz")
    parser.add_argument("--monitor", action="store_true", help="Use the training monitor subset")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
