"""One independently initialized two-output PINN per sparse observation set."""
from pathlib import Path

import torch
from torch import nn
import yaml

from equip.models.config import COEFFICIENT_NAMES
from equip.physics.derivatives import derivatives_from_predictions
from equip.physics.operators import residual_from_derivatives


def settings(family, task, path=Path("configs/pinn.yaml")):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    override = cfg.pop("families").get(family, {})
    cfg.update(override.get(task, override))
    return cfg


def _initial_parameters(seed, width, depth):
    """Match the parameter order of a linear/tanh network with two outputs."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        layers = [nn.Linear(incoming, width) for incoming in [2] + [width] * (depth-1)]
        layers.append(nn.Linear(width, 2))
        for layer in layers:
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
        return tuple(nn.ModuleList(layers).parameters())


class ParallelPINN(nn.Module):
    """Batched matrix multiplication keeps parameters and Adam moments separate."""

    def __init__(self, seeds, config, device):
        super().__init__()
        weights = [_initial_parameters(seed, config["width"], config["depth"]) for seed in seeds]
        self.layers = nn.ParameterList(nn.Parameter(torch.stack(group).detach().to(device))
                                       for group in zip(*weights))
        self.generators = [torch.Generator().manual_seed(int(seed) + 303) for seed in seeds]

    def forward(self, coords):
        hidden = 2*coords - 1
        for i in range(0, len(self.layers), 2):
            weight, bias = self.layers[i], self.layers[i+1]
            hidden = torch.baddbmm(bias[:, None], hidden, weight.transpose(1, 2))
            if i+2 < len(self.layers):
                hidden = hidden.tanh()
        x, y = coords.unbind(-1)
        u = 16*x*(1-x)*y*(1-y)*hidden[..., 0]
        return torch.stack((u, hidden[..., 1]), dim=-1)

    @torch.no_grad()
    def grid(self, size):
        axis = torch.linspace(0, 1, size, device=self.layers[0].device)
        coords = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)
        count = len(self.generators)
        chunks = [self(part.expand(count, -1, -1)) for part in coords.split(256)]
        return torch.cat(chunks, 1).reshape(count, size, size, 2).unbind(-1)


@torch.enable_grad()
def reconstruct(*, coefficients, coordinates, measurements, seeds, task,
                resolution, config, device, steps, after_update=None):
    """Minimize raw observation MSE plus the physical residual MSE."""
    if steps < 1 or task not in ("forward", "inverse"):
        raise ValueError("Expected a positive step budget and valid task")
    model = ParallelPINN(seeds, config, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                 betas=tuple(config["betas"]), eps=config["eps"])
    coeff, xy, y = (torch.as_tensor(data, dtype=torch.float32, device=device)
                    for data in (coefficients, coordinates, measurements))
    if coeff.shape != (len(seeds), len(COEFFICIENT_NAMES)) or y.shape != xy.shape[:2] or xy.shape != (len(seeds), 500, 2):
        raise ValueError("PINN requires 500 paired coordinates and one coefficient vector per case")
    scales = coeff.new_ones((len(seeds), 2))
    channel = int(task == "forward")
    for step in range(1, steps + 1):
        collocation = torch.stack([torch.rand((config["collocation"], 2), generator=g)
                                   for g in model.generators]).to(device).requires_grad_()
        optimizer.zero_grad(set_to_none=True)
        values = derivatives_from_predictions(model(collocation), collocation, scales)
        residual = residual_from_derivatives(values, coeff)
        obs = (model(xy)[..., channel] - y).square().mean(1)
        losses = obs + config["pde_weight"] * residual.square().mean(1)
        if not torch.isfinite(losses).all():
            raise FloatingPointError(f"Nonfinite PINN loss at update {step}")
        # A sum preserves the scale of each independent problem's gradient.
        losses.sum().backward()
        if not torch.stack([torch.isfinite(p.grad).all() for p in model.layers]).all():
            raise FloatingPointError(f"Nonfinite PINN gradients at update {step}")
        warm = min(1., step / config["warmup_steps"]) if config["warmup_steps"] else 1.
        decay = config["decay_rate"] ** (step / config["decay_steps"])
        optimizer.param_groups[0]["lr"] = config["learning_rate"] * warm * decay
        optimizer.step()
        if not torch.stack([torch.isfinite(p).all() for p in model.layers]).all():
            raise FloatingPointError(f"Nonfinite PINN parameters at update {step}")
        if after_update is not None:
            after_update(step, model)
    return model.grid(resolution)
