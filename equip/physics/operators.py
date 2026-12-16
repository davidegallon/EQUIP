"""Stationary advection, diffusion and reaction in physical coordinates."""

from configs import COEFFICIENT_NAMES


def residual_from_derivatives(values, coefficients, forcing=None):
    """Compute -ax*u_xx - ay*u_yy + bx*u_x + by*u_y + c*u + d*u**2 + beta*u**3 - f.

    Supervised training can supply a reference forcing. Reconstruction uses
    the predicted forcing so gradients reach both decoder outputs.
    """
    u = values["u"]
    if coefficients.shape != (u.shape[0], len(COEFFICIENT_NAMES)):
        raise ValueError("Physical coefficients must have shape (B,7)")
    forcing = values["f"] if forcing is None else forcing
    if forcing.shape != u.shape:
        raise ValueError("Physical forcing must match the (B,Q) solution shape")
    ax, ay, bx, by, c, d, beta = coefficients.unsqueeze(-1).unbind(dim=1)
    return (-ax * values["uxx"] - ay * values["uyy"]
            + bx * values["ux"] + by * values["uy"]
            + c * u + d * u.square() + beta * u.pow(3) - forcing)
