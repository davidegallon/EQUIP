"""Field reconstruction, line-stencil supervision, coordinate physics and denoising."""
import torch
from torch import nn

from equip.physics.derivatives import derivatives_from_predictions
from equip.physics.operators import residual_from_derivatives


def line_errors(predicted_u, reference_u, denominators):
    """Normalized MSE in ux, uy, uxx and uyy for a full row and column."""
    error = (predicted_u.double() - reference_u.double()).reshape(len(predicted_u), 2, -1)
    h = 1.0 / (error.shape[-1] - 1)
    left, center, right = error[:, :, :-2], error[:, :, 1:-1], error[:, :, 2:]
    first = (right - left) / (2 * h)
    second = (right - 2 * center + left) / h**2
    return torch.cat((first, second), dim=1).square().mean(dim=-1) / denominators


class AutoencoderLoss(nn.Module):
    """A single DDP forward connects the encoder to all three decoding branches."""

    def __init__(self, model, config):
        super().__init__()
        self.model = model
        self.cfg = config

    def forward(self, batch, step):
        cfg = self.cfg
        model = self.model
        coeff = batch["coefficients"]
        scales = batch["scales"]
        z = model.encode(batch["fields"], coeff)
        context = model.prepare_context(z, coeff)
        points = model.decode_context(context, batch["coords"])
        lines = model.decode_context(context, batch["line_coords"])
        labels = torch.cat((batch["values"], batch["line_values"]), dim=1) / scales[:, None]
        diff = torch.cat((points, lines), dim=1) - labels
        relative = diff.norm(dim=1) / labels.norm(dim=1).clamp_min(1e-6)
        loss = (diff.square().mean(dim=1) + cfg["relative_weight"] * relative).mean()
        if step < cfg["warmup_steps"]:
            return loss
        weight = min(1.0, (step - cfg["warmup_steps"] + 1) / max(1, cfg["ramp_steps"]))
        errors = line_errors(lines[..., 0].double() * scales[:, 0, None].double(),
                             batch["line_values"][..., 0], batch["denominators"])
        penalties = (cfg["fd_first_weight"] * errors[:, :2].mean()
                     + cfg["fd_second_weight"] * errors[:, 2:].mean())
        if step % cfg["derivative_every"] == 0:
            n = cfg["derivative_points"]
            xy = batch["coords"][:, :n].detach().requires_grad_(True)
            prediction = model.decode_context(context, xy)
            derivatives = derivatives_from_predictions(prediction, xy, scales)
            grads = torch.stack((derivatives["ux"], derivatives["uy"]), dim=-1)
            gradient_error = (grads - batch["gradients"][:, :n]) / batch["gradient_scales"][:, None]
            # Use the known forcing to prevent errors in f from canceling errors in L(u).
            residual = residual_from_derivatives(derivatives, coeff, batch["values"][:, :n, 1])
            penalties = (penalties + cfg["gradient_weight"] * gradient_error.square().mean()
                         + cfg["physics_weight"] * (residual / scales[:, 1, None]).square().mean())
        return loss + weight * penalties


class DiffusionLoss(nn.Module):
    """Sample independent noise inside each distributed denoising forward."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch, step):
        return self.model.loss_per_sample(batch["clean"], batch["coefficients"]).mean()
