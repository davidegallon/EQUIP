"""Export just the two inference networks and the physical/latent scales."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import torch

from ..models.config import COEFFICIENT_NAMES, FAMILIES
from ..solver import EQUIP


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def export_bundle(ae, edm, output, source_hashes):
    """Export a new, checked bundle. Read inference state dictionaries only."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new bundle directory: {output}")
    for key in ("dataset_identity", "field_scales", "model_config"):
        if ae[key] != edm[key]:
            raise ValueError(f"Autoencoder and denoiser disagree on {key}")
    if edm.get("ema") is not True:
        raise ValueError("The denoiser checkpoint must contain the selected EMA parameters")
    if (edm["autoencoder_sha256"] != source_hashes["autoencoder"]
            or edm["autoencoder_epoch"] != ae["epoch"]):
        raise ValueError("The denoiser was trained with a different encoder")
    if ae.get("smoke") or edm.get("smoke"):
        raise ValueError("Use full training checkpoints for an inference release")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        torch.save(ae["weights"], stage / "autoencoder.pt")
        torch.save(edm["weights"], stage / "diffusion.pt")
        norm = dict(field_scales=ae["field_scales"], latent_mean=edm["latent_mean"].tolist(),
                    latent_std=edm["latent_std"].tolist())
        write_json(stage / "normalization.json", norm)
        hashes = {p.name: digest(p) for p in sorted(stage.iterdir())}
        manifest = dict(format_version=1, families=FAMILIES, coefficients=COEFFICIENT_NAMES,
                        model_config=ae["model_config"], architecture_config=edm["architecture_config"],
                        edm_config=edm["edm_config"],
                        training_checkpoint_sha256=source_hashes, autoencoder_epoch=ae["epoch"],
                        diffusion_epoch=edm["epoch"], diffusion_weights="ema", sha256=hashes)
        write_json(stage / "manifest.json", manifest)
        EQUIP.from_pretrained(stage, device="cpu")
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--autoencoder", type=Path, default=Path("runs/autoencoder/best.pt"))
    parser.add_argument("--diffusion", type=Path, default=Path("runs/diffusion/best.pt"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ae, edm = [torch.load(p, map_location="cpu", weights_only=True)
               for p in (args.autoencoder, args.diffusion)]
    export_bundle(ae, edm, args.output, dict(autoencoder=digest(args.autoencoder),
                                             diffusion=digest(args.diffusion)))


if __name__ == "__main__":
    main()
