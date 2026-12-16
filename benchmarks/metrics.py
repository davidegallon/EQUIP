"""Physical-grid error and cohort summaries."""
import json
import os
from pathlib import Path
import tempfile

import numpy as np


NATIVE_GRID = 256
EXTERNAL_GRID = 128


def reference_grid(fields, axis, resolution):
    """Score only on the source mesh, with the original field values."""
    if (fields.ndim != 4 or fields.shape[1:] != (2, resolution, resolution)
            or np.shape(axis) != (resolution,) or not np.allclose(axis, np.linspace(0., 1., resolution))):
        raise ValueError(f"Expected reference fields on the {resolution} × {resolution} scoring grid")
    return fields


def relative_l2(prediction, reference, family):
    """One unweighted physical relative L2 percentage per case, evaluated in float64."""
    x = np.asarray(prediction, dtype=np.float64)
    y = np.asarray(reference, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 3:
        raise ValueError(f"Expected matching [B,N,N] fields, got {x.shape} and {y.shape}")
    if family == "helmholtz":
        x, y = x[:, 1:-1, 1:-1], y[:, 1:-1, 1:-1]
    denom = np.linalg.norm(y.reshape(len(y), -1), axis=1)
    if (denom <= 0).any() or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Relative error requires finite fields and a nonzero reference for every case")
    return 100 * np.linalg.norm((x-y).reshape(len(x), -1), axis=1) / denom


def summary(chunks):
    errors = np.concatenate(chunks).astype(np.float64)
    if not len(errors) or not np.isfinite(errors).all():
        raise ValueError("Missing or non-finite error")
    return dict(mean=float(errors.mean()), median=float(np.median(errors)),
                p95=float(np.percentile(errors, 95)), worst=float(errors.max()))


def save(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as file:
        tmp = Path(file.name)
    try:
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    print(path, flush=True)
