"""Dirichlet sine expansion for Poisson and real Helmholtz equations."""

from functools import lru_cache
import math

import numpy as np

from ..forcing import SOURCE_MODES, WARP_SCALE, WARP_SHIFT, _grid, _points


@lru_cache(maxsize=12)
def warped_cosine_to_sine(modes, cosine_modes=SOURCE_MODES):
    """Exact L2 projection onto sqrt(2)*sin(m*pi*x), including phase warp.

    Integrate each sine/cosine product with sinc, avoiding division by a
    near-zero frequency difference. Reflection symmetry gives exact parity zeros.
    """
    if int(modes) != modes or modes < 1 or int(cosine_modes) != cosine_modes or cosine_modes < 1:
        raise ValueError("Mode counts must be positive integers")
    m = np.arange(1, int(modes)+1, dtype=np.float64)[:, None]
    k = np.arange(int(cosine_modes), dtype=np.float64)[None, :]
    plus = math.pi*(m + WARP_SCALE*k)
    minus = math.pi*(m - WARP_SCALE*k)
    phase = math.pi*WARP_SHIFT*k
    projection = (np.sinc(plus/(2*math.pi))*np.sin(phase+plus/2)
                  + np.sinc(minus/(2*math.pi))*np.sin(-phase+minus/2))
    projection[:, 0] = math.sqrt(2.0)*np.sinc(m[:, 0]/2)*np.sin(math.pi*m[:, 0]/2)
    projection[((m+k).astype(np.int64) % 2) == 0] = 0.0
    projection.setflags(write=False)
    return projection


def solve(case, coeff, modes):
    """Project the continuous forcing and invert the diagonal spatial operator."""
    if any(case.get(k, 0.) != 0 for k in ("bx", "by", "d", "beta")):
        raise ValueError("Spectral solver requires a linear operator without drift")
    projection = warped_cosine_to_sine(modes, len(coeff))
    rhs = projection @ coeff @ projection.T
    indices = np.arange(1, modes+1, dtype=float)
    diagonal = math.pi**2 * (case["ax"] * indices[:, None]**2 +
                             case["ay"] * indices[None, :]**2) + case["c"]
    if np.min(np.abs(diagonal)) < 1e-10:
        raise ValueError("Singular spectral operator")
    return {"coeff": rhs / diagonal}


def solution_grid(solution, axis, y_axis=None, dx=0, dy=0):
    return _grid(solution["coeff"], axis, axis if y_axis is None else y_axis, "sin", dx, dy)


def solution_points(solution, coords, dx=0, dy=0):
    return _points(solution["coeff"], coords, "sin", dx, dy)


def evaluate(solution, coords):
    return np.column_stack([solution_points(solution, coords, dx, dy)
                            for dx, dy in ((0, 0), (1, 0), (0, 1))])
