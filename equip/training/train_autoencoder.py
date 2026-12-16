"""Train the joint field autoencoder on the stationary dataset."""
from dataclasses import asdict

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from configs import FAMILIES
from equip.data.dataset import FieldDataset, fd_denominators, field_info, validation_rows
from equip.models.autoencoder import Autoencoder
from equip.models.config import ModelConfig
from equip.physics.derivatives import derivatives_from_predictions
from equip.physics.operators import residual_from_derivatives
from .losses import AutoencoderLoss, line_errors
from .utils import arguments, fit, training_session


VALIDATION_COLUMNS = (
    ("u_relative_l2", "u"), ("f_relative_l2", "f"),
    ("ux_relative_l2", "AD ux"), ("uy_relative_l2", "AD uy"),
    ("operator_relative_l2", "AD operator"),
    ("fd_ux_normalized_rmse", "FD ux"), ("fd_uy_normalized_rmse", "FD uy"),
    ("fd_uxx_normalized_rmse", "FD uxx"), ("fd_uyy_normalized_rmse", "FD uyy"),
)


def validation_dataset(data, info, cfg, denoms, *, full=False):
    """Fixed validation probes and grid lines for the monitor or the complete split."""
    rows = np.flatnonzero(info["split"] == 1)
    seed = cfg["seed"] + 701
    if not full:
        selected = validation_rows(info["family"][rows], info["fixed"][rows],
                                   cfg["validation_per_family"], seed)
        rows = rows[selected]
    if denoms is None or not np.isfinite(denoms[rows]).all() or (denoms[rows] <= 0).any():
        raise ValueError("Validation requires positive finite line normalization energies")
    return FieldDataset(data, info, rows, seed, cfg["validation_queries"], denoms)


def format_validation(result):
    """Display mean per-case errors as percentages, retaining ratios in the result."""
    headers = ["Family", "Cases"] + [label + " %" for _, label in VALIDATION_COLUMNS]
    rows = [headers, ["---"] + ["---:"] * (len(headers) - 1)]
    for family, group in result["by_family"].items():
        errors = [f"{100*group['mean'][key]:.4f}" for key, _ in VALIDATION_COLUMNS]
        rows.append([family, str(group["count"]), *errors])
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


@torch.enable_grad()
def validate(model, device, dataset, cfg):
    """Evaluate off-grid fields and AD errors, plus centered FD errors on two grid lines."""
    observations = []
    loader = DataLoader(dataset, batch_size=1, generator=torch.Generator().manual_seed(cfg["seed"]))
    for batch in loader:
        coeff = batch["coefficients"].to(device)
        scales = batch["scales"].to(device)
        coords = batch["coords"].to(device)
        target = batch["values"].to(device)
        chunk = cfg["validation_chunk"]
        with torch.no_grad():
            z = model.encode(batch["fields"].to(device), coeff)
            context = model.prepare_context(z, coeff)
            pred = torch.cat([model.decode_context(context, xy) for xy in coords.split(chunk, dim=1)], 1)
            diff = (pred * scales[:, None] - target).double()
            fields = diff.norm(dim=1) / target.double().norm(dim=1).clamp_min(1e-12)
            # Use the same context and physical grid values as the training objective.
            lines = batch["line_coords"].to(device)
            u = torch.cat([model.decode_context(context, xy)[..., 0]
                           for xy in lines.split(128, dim=1)], dim=1)
            fd = line_errors(u.double() * scales[:, 0, None].double(),
                             batch["line_values"][..., 0].to(device),
                             batch["denominators"].to(device)).sqrt()

        count = cfg["validation_derivative_points"]
        residuals, gradients = [], []
        for xy in coords[:, :count].split(chunk, dim=1):
            xy = xy.detach().requires_grad_(True)
            values = derivatives_from_predictions(model.decode_context(context, xy), xy, scales, create_graph=False)
            values = {k:v.detach() for k,v in values.items()}
            residuals.append(residual_from_derivatives(values, coeff, torch.zeros_like(values["u"])))
            gradients.append(torch.stack((values["ux"], values["uy"]), dim=-1))
        forcing = target[:, :count, 1]
        operator = (torch.cat(residuals, dim=1) - forcing).double().norm() / forcing.double().norm().clamp_min(1e-12)
        grad_ref = batch["gradients"][:, :count].to(device).double()
        grad_diff = torch.cat(gradients, dim=1).double() - grad_ref
        grad_error = grad_diff.norm(dim=1) / grad_ref.norm(dim=1).clamp_min(1e-12)
        errors = torch.cat((fields[0], grad_error[0], operator[None], fd[0]))
        observations.append([int(batch["family"][0]), *errors.tolist()])
    records = np.asarray(observations)
    if not len(records) or not np.isfinite(records).all():
        raise FloatingPointError("Nonfinite autoencoder validation errors")
    by_family = {}
    means = []
    for fid, family in enumerate(FAMILIES):
        cases = records[records[:, 0] == fid, 1:]
        if not len(cases):
            raise ValueError(f"No validation rows for {family}")
        means.append(cases.mean(0))
        mean = {key: float(value) for (key, _), value in zip(VALIDATION_COLUMNS, means[-1])}
        by_family[family] = dict(count=len(cases), mean=mean)
    means = np.stack(means)
    # Checkpoint selection uses the operator and field errors only.
    return dict(score=float(means[:, 4].mean()), value=float(means[:, :2].mean()),
                fields=means[:, :2].tolist(), operator=means[:, 4].tolist(),
                gradients=means[:, 2:4].tolist(), by_family=by_family)


def main():
    args, config = arguments("autoencoder")
    cfg = config["training"]
    if args.smoke:
        cfg.update(warmup_steps=0, ramp_steps=1, derivative_points=4, queries=8,
                   validation_queries=8, validation_derivative_points=4)
    if (cfg["derivative_points"] > cfg["queries"]
            or cfg["validation_derivative_points"] > cfg["validation_queries"]
            or min(cfg["derivative_every"], cfg["derivative_points"], cfg["validation_chunk"],
                   cfg["validation_derivative_points"]) < 1):
        raise ValueError("Check derivative counts, query counts and chunk size")
    model_config = ModelConfig(**config["model_config"])
    with training_session(args, cfg["seed"]) as session:
        rank, world, _ = session
        info = field_info(args.data)
        if info["smoke"] != args.smoke:
            raise ValueError("Use --smoke only with the demo dataset")
        if (len(info["axis"]),) * 2 != (model_config.grid_x, model_config.grid_y):
            raise ValueError("Model grid and physical data resolution must agree")
        # Build reference energies once, before any rank starts loading training rows.
        cache = args.output / "fd_energy.npz"
        if rank == 0:
            denoms = fd_denominators(args.data, info, cfg["fd_floor_fraction"], cache)
        if world > 1:
            dist.barrier()
        if rank != 0:
            denoms = fd_denominators(args.data, info, cfg["fd_floor_fraction"], cache)
        train = FieldDataset(args.data, info, np.flatnonzero(info["split"] == 0),
                             cfg["seed"], cfg["queries"], denoms)
        val = validation_dataset(args.data, info, cfg, denoms)
        objective = AutoencoderLoss(Autoencoder(model_config), cfg)
        metadata = dict(dataset_identity=info["identity"], field_scales=info["scales"].tolist(),
                        model_config=asdict(model_config), smoke=args.smoke, training=cfg)
        def evaluate(model, device):
            metrics = validate(model, device, val, cfg)
            print(format_validation(metrics), flush=True)
            return metrics

        try:
            fit(args, config, session, objective, train, evaluate, metadata)
        finally:
            val.close()


if __name__ == "__main__":
    main()
