"""Numerical resolution checks and independent finite-element audits."""
import numpy as np
from scipy.interpolate import RectBivariateSpline

from .solvers import finite_element as fem


def query_points(seed):
    """Uniform interior queries plus 128 samples in a thin strip along each side."""
    rng = np.random.default_rng([seed, 717])
    uniform = rng.uniform(0., 1., (1024, 2))
    strip = rng.uniform(0., 1., (512, 2))
    for side in range(4):
        distance = rng.uniform(0., 6/255, 128)
        strip[side*128:(side+1)*128, side//2] = distance if side % 2 == 0 else 1.-distance
    # Evaluate at the coordinates actually stored in the HDF5 file.
    return np.concatenate([uniform, strip]).astype(np.float32).astype(np.float64)


def differences(candidate, reference):
    """Return maximum relative field and gradient changes across both probe sets."""
    errors = []
    for rows in (slice(0, 1024), slice(1024, None)):
        a, b = candidate[rows], reference[rows]
        errors.append([np.linalg.norm(a[:, cols] - b[:, cols]) / max(np.linalg.norm(b[:, cols]), 1e-30)
                       for cols in (0, slice(1, 3))])
    return np.max(errors, axis=0)


def interpolation_error(grid, axis, points, reference):
    """Compare spline reconstruction of stored u against the fine numerical solution."""
    interp = RectBivariateSpline(axis, axis, grid)
    values = np.column_stack([interp.ev(points[:, 0], points[:, 1], dx=dx, dy=dy)
                              for dx, dy in ((0, 0), (1, 0), (0, 1))])
    return differences(values, reference)


def audit(case, source, points, expected, config):
    """Q2/SUPG checks use separate meshes and an increased quadrature order."""
    tolerances = np.array([config["field_tolerance"], config["gradient_tolerance"]])
    coefficients = tuple(case[key] for key in ("ax", "ay", "bx", "by", "c", "d", "beta"))

    def compare(first, second):
        change = fem.compare_references(first, second)
        return np.array([change["relative_l2_change"], change["relative_gradient_change"]])

    previous = None
    last_change = None
    for cells in config["fem_cells"]:
        current = fem.Q2Operator(coefficients, cells, order=6).solve(source, initial=previous)
        if previous is not None:
            change = compare(previous, current)
            if (last_change is not None and np.all(change <= last_change)
                    and np.all(change <= tolerances)):
                high = fem.Q2Operator(coefficients, cells, order=8).solve(source, initial=current)
                u, grad = fem.evaluate(high, points, gradients=True)
                errors = differences(expected, np.column_stack((u, grad)))
                if np.all(compare(current, high) <= tolerances/10) and np.all(errors <= tolerances):
                    return errors
            last_change = change
        previous = current
    raise RuntimeError(f"Independent reference checks unresolved at row {case['row']}")
