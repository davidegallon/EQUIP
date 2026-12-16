"""Lazy, per-worker readers for the stationary field and latent datasets."""
import json
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np
from torch.utils.data import Dataset

from configs import COEFFICIENT_NAMES


def field_info(path):
    with h5py.File(path, "r") as h:
        if not h.attrs.get("finalized", False):
            raise ValueError(f"Unfinished dataset: {path}")
        split = h["split"][:]
        family = h["family_id"][:]
        axis = h["grid_axis"][:].astype(np.float64)
        n = len(split)
        if (h["fields"].shape != (n, 2, len(axis), len(axis))
                or h["coefficients"].shape != (n, len(COEFFICIENT_NAMES))
                or tuple(json.loads(h.attrs["coefficient_names"])) != COEFFICIENT_NAMES
                or not np.isin(family, range(6)).all()
                or not np.isin(split, (0, 1, 2)).all()
                or not np.allclose(axis, np.linspace(0, 1, len(axis)))):
            raise ValueError("Invalid stationary grid, coefficient layout or split labels")
        scales = h["scales"][:]
        gradients = h["gradient_scales"][:]
        for values in (scales, gradients):
            if values.shape != (6, 2) or not np.isfinite(values).all() or np.any(values <= 0):
                raise ValueError("Each family needs two positive physical RMS scales")
        fixed = ((family < 2) & (h["coefficients"][:, 0] == 1) & (h["coefficients"][:, 1] == 1)
                 & ((family == 0) | (h["coefficients"][:, 4] == -1)))
        return dict(identity=str(h.attrs["identity_sha256"]), split=split, family=family,
                    axis=axis, scales=scales, gradient_scales=gradients,
                    fixed=fixed, smoke=bool(h.attrs.get("smoke", False)))


def validation_rows(families, fixed, per_family, seed):
    """Alternate variable-operator and fixed-operator examples within each family.

    Input arrays only cover the validation split. Return positions within those arrays.
    """
    selection = []
    for family in range(6):
        rng = np.random.default_rng([seed, 8107, family])
        pool = np.flatnonzero(families == family)
        if len(pool) == 0:
            raise ValueError(f"Missing family {family} in validation")
        queues = [rng.permutation(pool[fixed[pool] == flag]).tolist() for flag in (False, True)]
        count = min(per_family, len(pool))
        while count:
            for queue in queues:
                if queue and count:
                    selection.append(queue.pop())
                    count -= 1
    return np.asarray(selection, dtype=np.int64)


def fd_denominators(path, info, fraction, cache):
    """Full interior derivative energies for training and validation, with training-only floors."""
    if not 0 < fraction <= 1:
        raise ValueError("The FD energy floor fraction must be in (0, 1]")
    cache = Path(cache)
    train = info["split"] == 0
    rows = np.flatnonzero(train | (info["split"] == 1))
    pending = rows
    energy = np.zeros((len(info["family"]), 4), dtype=np.float64)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as archive:
            if str(archive["identity"]) != info["identity"]:
                raise ValueError("The gradient energy cache belongs to another dataset")
            saved = archive["energy"]
            if saved.shape != energy.shape:
                raise ValueError("Invalid gradient energy cache shape")
            # A cache with training energies alone only needs a pass over validation rows.
            if "rows" in archive:
                if not np.array_equal(archive["rows"], rows):
                    raise ValueError("Gradient energy cache split differs from the dataset")
                energy[rows] = saved[rows]
                pending = []
            else:
                energy[train] = saved[train]
                pending = np.flatnonzero(info["split"] == 1)
    if len(pending):
        h = 1.0 / (len(info["axis"]) - 1)
        with h5py.File(path, "r") as source:
            for i, row in enumerate(pending):
                u = source["fields"][row, 0].astype(np.float64)
                for dim, grid in enumerate((u, u.T)):
                    right, left = grid[2:, 1:-1], grid[:-2, 1:-1]
                    gradient = (right - left) / (2 * h)
                    curvature = (right - 2 * grid[1:-1, 1:-1] + left) / h**2
                    energy[row, dim] = np.mean(gradient**2)
                    energy[row, dim + 2] = np.mean(curvature**2)
                if (i + 1) % 5000 == 0:
                    print(f"Derivative references: {i+1}/{len(pending)}", flush=True)
    if not np.isfinite(energy).all() or (energy < 0).any():
        raise ValueError("Invalid derivative energies")
    if len(pending):
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache.parent) as temp:
            temporary = Path(temp) / "energy.npz"
            np.savez(temporary, identity=info["identity"], energy=energy, rows=rows)
            os.replace(temporary, cache)
    for family in range(6):
        members = rows[info["family"][rows] == family]
        training_members = members[train[members]]
        if training_members.size == 0:
            raise ValueError(f"Missing family {family} in training")
        floor = np.maximum(energy[training_members].mean(0) * fraction, 1e-30)
        energy[members] = np.maximum(energy[members], floor)
    return energy


class H5Rows(Dataset):
    """A worker opens its own handle after process creation."""

    def __init__(self, path, rows):
        self.path = str(path)
        self.rows = np.asarray(rows, dtype=np.int64)
        self.epoch = 0
        self._file = None

    @property
    def file(self):
        if self._file is None:
            self._file = h5py.File(self.path, "r")
        return self._file

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    def __len__(self):
        return len(self.rows)


class FieldDataset(H5Rows):
    """Read both fields and sample off-grid points and two entire coordinate lines."""

    def __init__(self, path, info, rows, seed, queries=0, denominators=None):
        super().__init__(path, rows)
        self.info = info
        self.seed = seed
        self.queries = queries
        self.denominators = denominators

    def __getitem__(self, index):
        h = self.file
        row = int(self.rows[index])
        family = int(self.info["family"][row])
        scales = self.info["scales"][family].astype(np.float32)
        fields = h["fields"][row].astype(np.float32)
        sample = dict(row=row, family=family, scales=scales, fields=fields / scales[:, None, None],
                      coefficients=h["coefficients"][row].astype(np.float32))
        if not self.queries:
            return sample
        rng = np.random.default_rng([self.seed, self.epoch, row])
        coords = h["query_coords"][row].astype(np.float32)
        interior = np.flatnonzero(((coords > 0) & (coords < 1)).all(axis=1))
        if len(interior) < self.queries:
            raise ValueError(f"Row {row} has fewer than {self.queries} interior query points")
        chosen = rng.choice(interior, self.queries, replace=False)
        sample.update(coords=coords[chosen], values=h["query_values"][row][chosen].astype(np.float32),
                      gradients=h["query_gradients"][row][chosen].astype(np.float32),
                      gradient_scales=self.info["gradient_scales"][family].astype(np.float32))
        if self.denominators is not None:
            axis = self.info["axis"]
            rng = np.random.default_rng([self.seed, self.epoch, row, 51791])
            y, x = rng.integers(1, len(axis) - 1, size=2)
            line_x = np.column_stack((axis, np.full_like(axis, axis[y])))
            line_y = np.column_stack((np.full_like(axis, axis[x]), axis))
            sample.update(line_coords=np.concatenate([line_x, line_y]).astype(np.float32),
                          line_values=np.concatenate([fields[:, :, y].T, fields[:, x, :].T]),
                          denominators=self.denominators[row])
        return sample


class LatentDataset(H5Rows):
    def __init__(self, path, rows, mean, std):
        super().__init__(path, rows)
        self.mean = mean
        self.std = std

    def __getitem__(self, index):
        pos = int(self.rows[index])
        h = self.file
        return dict(clean=(h["latents"][pos] - self.mean) / self.std,
                    coefficients=h["coefficients"][pos], family=int(h["family_id"][pos]),
                    row=int(h["row"][pos]))
