"""Load released DiffusionPDE Poisson/Helmholtz test records in physical units."""
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat

from equip.data.observations import external_indices, readings
from equip.models.config import COEFFICIENT_NAMES
from .metrics import EXTERNAL_GRID


def _read_mat(path, key, rows):
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as source:
            data = source[key]
            if data.ndim != 3 or data.shape[:2] != (EXTERNAL_GRID, EXTERNAL_GRID) or data.shape[2] < 1000:
                raise ValueError(f"Expected MATLAB v7.3 [{EXTERNAL_GRID},{EXTERNAL_GRID},N>=1000] for {key}")
            # MATLAB v7.3 exposes reversed dimension order to h5py.
            return np.stack([data[:, :, int(i)] for i in rows])
    data = loadmat(path, variable_names=[key])[key]
    if data.ndim != 3 or data.shape[1:] != (EXTERNAL_GRID, EXTERNAL_GRID) or len(data) < 1000:
        raise ValueError(f"Expected MATLAB v5 [N>=1000,{EXTERNAL_GRID},{EXTERNAL_GRID}] for {key}")
    return data[rows].transpose(0, 2, 1)


def load(args):
    family = args.family
    if family not in ("poisson", "helmholtz") or not 1 <= args.cases <= 1000:
        raise ValueError("Choose Poisson or Helmholtz and 1 to 1000 cases")
    path = Path(args.data)
    if path.is_dir():
        direct = path / (family + ".mat")
        path = direct if direct.is_file() else path / family / direct.name
    permutation = np.random.default_rng(0).permutation(1000)
    # Nested deterministic cohorts of 32, 100 and 500 samples.
    rows = np.concatenate((np.sort(permutation[:32]), np.sort(permutation[32:100]),
                           permutation[100:]))[:args.cases]
    u = _read_mat(path, "phi_data" if family == "poisson" else "psi_data", rows)
    f = -_read_mat(path, "f_data", rows)
    if u.shape != f.shape or u.shape != (len(rows), EXTERNAL_GRID, EXTERNAL_GRID):
        raise ValueError(f"Both reference fields must use the {EXTERNAL_GRID} × {EXTERNAL_GRID} grid")
    if not np.isfinite(u).all() or not np.isfinite(f).all():
        raise ValueError("Nonfinite released fields")
    if np.any(u[:, [0, -1], :]) or np.any(u[:, :, [0, -1]]):
        raise ValueError("Expected a zero Dirichlet solution on the released mesh")
    coefficients = np.zeros((len(rows), len(COEFFICIENT_NAMES)), dtype=np.float64)
    coefficients[:, :2] = 1.
    coefficients[:, 4] = -float(family == "helmholtz")
    axis = np.linspace(0., 1., u.shape[1])
    fields = np.stack((u, f), axis=1)
    indices = np.stack([external_indices(row, family, args.task, len(axis)) for row in rows])
    coords, values = readings(fields, axis, indices, args.task)
    return rows, coefficients, coords, values, fields, axis


if __name__ == "__main__":
    from benchmarks.native import evaluate, parser
    evaluate(parser(external=True).parse_args(), load)
