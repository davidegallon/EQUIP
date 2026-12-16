"""Reproducible sensor masks defined independently of field values."""
import numpy as np


NATIVE_SEED = 20261117


def native_indices(row, size=256, count=500):
    """Draw distinct interior nodes in flattened (x,y) order for either task."""
    rng = np.random.default_rng([NATIVE_SEED, int(row), 29])
    inner = size - 2
    if inner <= 0 or count < 1 or count > inner**2:
        raise ValueError("Invalid number of interior observations")
    positions = rng.choice(inner**2, count, replace=False)
    x, y = np.unravel_index(positions, (inner, inner))
    return (x + 1) * size + y + 1


def external_indices(row, family, task, size):
    """Convert DiffusionPDE's field-specific row-major masks to (x,y) order."""
    if family not in ("poisson", "helmholtz") or task not in ("forward", "inverse"):
        raise ValueError("Unknown DiffusionPDE family or direction")
    if size**2 < 500 or (family == "helmholtz" and task == "forward" and (size-2)**2 < 500):
        raise ValueError("Insufficient independent sensor locations in the input grid")
    rng = np.random.default_rng(2 * int(row) + int(task == "inverse"))
    y, x = np.unravel_index(rng.choice(size**2, 500, replace=False), (size, size))
    indices = x * size + y
    if family == "helmholtz" and task == "forward":
        edge = (x == 0) | (x == size-1) | (y == 0) | (y == size-1)
        available = np.zeros((size, size), dtype=bool)
        available[1:-1, 1:-1] = True
        available.ravel()[indices] = False
        generator = np.random.default_rng([20261104, 62061, 1, int(row)])
        indices[edge] = generator.choice(np.flatnonzero(available), int(edge.sum()), replace=False)
    return indices


def readings(fields, axis, indices, task):
    """Return only coordinates and measured values for the observed field."""
    if task not in ("forward", "inverse"):
        raise ValueError("Expected forward or inverse")
    axis, indices = np.asarray(axis), np.asarray(indices)
    if fields.shape != (len(indices), 2, len(axis), len(axis)) or indices.ndim != 2:
        raise ValueError("Expected fields [B,2,N,N] and indices [B,M]")
    x, y = np.unravel_index(indices, (len(axis), len(axis)))
    coords = np.stack((axis[x], axis[y]), axis=-1)
    values = fields[np.arange(len(indices))[:, None], int(task == "forward"), x, y]
    return coords.astype(np.float32), values.astype(np.float32)
