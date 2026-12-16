"""Common Gaussian forcing on the continuous unit square."""

from functools import lru_cache
import math

import numpy as np

SOURCE_MODES = 128
WARP_SCALE = 127.0 / 128.0
WARP_SHIFT = 0.5 / 128.0


def source_coefficients(seed):
    """Return C_f=-C_a, float64; deliberately no per-realization rescaling."""
    k = np.arange(SOURCE_MODES, dtype=np.float64)
    weights = 3.0 / (math.pi**2 * (k[:, None]**2 + k[None, :]**2) + 9.0)
    weights[0, 0] = 0.0
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    return -rng.standard_normal((SOURCE_MODES, SOURCE_MODES)) * weights


def _coefficient_array(coeff):
    coeff = np.asarray(coeff, dtype=np.float64)
    if coeff.ndim != 2 or coeff.shape[0] != coeff.shape[1] or not len(coeff):
        raise ValueError("Coefficients must be a nonempty square matrix")
    if not np.isfinite(coeff).all():
        raise ValueError("Nonfinite coefficients")
    return coeff


def _axis(axis):
    axis = np.asarray(axis, dtype=np.float64)
    if axis.ndim != 1 or not np.isfinite(axis).all():
        raise ValueError("Axis must be one-dimensional and finite")
    if np.any((axis < 0) | (axis > 1)):
        raise ValueError("Coordinates must belong to [0,1]")
    return axis


def _basis_values(axis, modes, kind, derivative):
    if derivative not in (0, 1, 2):
        raise ValueError("Only derivatives of order 0, 1 or 2 are supported")
    axis = _axis(axis)
    if kind == "warped_cos":
        k = np.arange(modes, dtype=np.float64)
        omega = math.pi * WARP_SCALE * k
        phase = np.outer(axis, omega) + math.pi * WARP_SHIFT * k
        value = math.sqrt(2.0) * np.cos(phase + derivative*math.pi/2) * omega**derivative
        value[:, 0] = 1.0 if derivative == 0 else 0.0
    elif kind == "sin":
        omega = math.pi * np.arange(1, modes+1, dtype=np.float64)
        value = math.sqrt(2.0) * np.sin(np.outer(axis, omega) + derivative*math.pi/2) * omega**derivative
        if derivative % 2 == 0:
            value[(axis == 0) | (axis == 1)] = 0.0
    else:
        raise ValueError("Unknown basis")
    return value


@lru_cache(maxsize=20)
def _grid_basis(axis_tuple, modes, kind, derivative):
    value = _basis_values(np.asarray(axis_tuple), modes, kind, derivative)
    value.setflags(write=False)
    return value


def _grid(coeff, x, y, kind, dx, dy):
    coeff = _coefficient_array(coeff)
    x, y = _axis(x), _axis(y)
    left = _grid_basis(tuple(x), len(coeff), kind, dx)
    right = _grid_basis(tuple(y), len(coeff), kind, dy)
    return left @ coeff @ right.T


def _points(coeff, coords, kind, dx, dy):
    coeff = _coefficient_array(coeff)
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim < 1 or coords.shape[-1] != 2:
        raise ValueError("Coordinates must have trailing dimension 2")
    shape = coords.shape[:-1]
    flat = coords.reshape(-1, 2)
    result = np.empty(len(flat), dtype=np.float64)
    for start in range(0, len(flat), 256):
        q = flat[start:start+256]
        left = _basis_values(q[:, 0], len(coeff), kind, dx) @ coeff
        right = _basis_values(q[:, 1], len(coeff), kind, dy)
        result[start:start+len(q)] = np.sum(left*right, axis=1)
    return result.reshape(shape)


def forcing_grid(coeff, axis, y_axis=None, dx=0, dy=0):
    return _grid(coeff, axis, axis if y_axis is None else y_axis, "warped_cos", dx, dy)


def forcing_points(coeff, coords, dx=0, dy=0):
    return _points(coeff, coords, "warped_cos", dx, dy)


def quadrature_forcing(coeff, coords):
    """Reuse basis evaluations over Cartesian products in a finite-element batch."""
    flat = coords.reshape(-1, 2)
    x, ix = np.unique(flat[:, 0], return_inverse=True)
    y, iy = np.unique(flat[:, 1], return_inverse=True)
    if len(x) * len(y) <= max(65536, 2 * len(flat)):
        return forcing_grid(coeff, x, y)[ix, iy].reshape(coords.shape[:-1])
    return forcing_points(coeff, coords)
