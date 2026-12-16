"""Measure sparse reconstruction on a fixed native test cohort."""
import argparse
from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np
import torch

from equip import EQUIP
from equip.data.observations import NATIVE_SEED, native_indices, readings
from equip.models.config import COEFFICIENT_NAMES, FAMILIES
from . import metrics, pinn


def load(args):
    fid = FAMILIES.index(args.family)
    with h5py.File(args.data, "r") as source:
        if not source.attrs.get("finalized", False):
            raise ValueError("A finalized native dataset is required")
        pool = np.flatnonzero((source["split"][:] == 2) & (source["family_id"][:] == fid))
        if not 1 <= args.cases <= len(pool):
            raise ValueError(f"{args.family} has {len(pool)} available test rows")
        rows = np.random.default_rng([NATIVE_SEED, fid, 17]).permutation(pool)[:args.cases]
        # HDF5 requires increasing indices. Individual field reads avoid a large
        # multi-dimensional HDF5 point selection for unsorted batches.
        sorted_rows = np.sort(rows)
        if len(np.unique(source["source_id"][sorted_rows])) != len(rows):
            raise ValueError("Repeated source IDs in test cohort")
        coeff = source["coefficients"][sorted_rows][np.searchsorted(sorted_rows, rows)]
        axis = source["grid_axis"][:]
        fields = np.stack([source["fields"][row] for row in rows])
    metrics.reference_grid(fields, axis, metrics.NATIVE_GRID)
    if (not np.isfinite(fields).all() or coeff.shape != (len(rows), len(COEFFICIENT_NAMES))
            or not np.isfinite(coeff).all()):
        raise ValueError("Invalid native field, grid or operator data")
    masks = np.stack([native_indices(row, size=len(axis)) for row in rows])
    coords, values = readings(fields, axis, masks, args.task)
    return rows, coeff, coords, values, fields, axis


def parser(external=False, timing=False):
    description = ("Time sparse reconstruction on external records." if timing else
                   "Evaluate EQUIP or independent PINNs on identical sparse observations.")
    p = argparse.ArgumentParser(description=description)
    p.set_defaults(dataset="diffusionpde" if external else "native")
    p.add_argument("--data", type=Path, required=True, help="Native HDF5 or released DiffusionPDE test MAT file")
    p.add_argument("--family", choices=FAMILIES[:2] if external else FAMILIES, required=True)
    p.add_argument("--task", choices=("forward", "inverse"), required=True)
    methods = ("equip", "pinn", "fundps", "diffusionpde") if timing else ("equip", "pinn")
    p.add_argument("--method", choices=methods, default="equip")
    p.add_argument("--pretrained", type=Path, default=Path("pretrained"))
    p.add_argument("--pinn-config", type=Path, default=Path("configs/pinn.yaml"))
    p.add_argument("--pinn-steps", type=int)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cases", type=int, default=None if timing else 500)
    p.add_argument("--output", type=Path, default=Path("results"))
    grid = metrics.EXTERNAL_GRID if external else metrics.NATIVE_GRID
    p.add_argument("--resolution", type=int, choices=(grid,), default=grid)
    if not timing:
        p.add_argument("--batch-size", type=int, default=32)
        p.add_argument("--quick-check", action="store_true", help="Short installation check, no accuracy report")
    return p


def digest(*arrays):
    checksum = sha256()
    for array in arrays:
        value = np.ascontiguousarray(array)
        checksum.update(str((value.shape, value.dtype.str)).encode())
        checksum.update(value.tobytes())
    return checksum.hexdigest()


class Reconstructor:
    """Only coefficients, sensor inputs and case identifiers cross the solver boundary."""

    def __init__(self, args, timing=False):
        self.family, self.task = args.family, args.task
        self.resolution = metrics.EXTERNAL_GRID if args.dataset == "diffusionpde" else metrics.NATIVE_GRID
        self.timing = timing
        self.device = torch.device(args.device)
        self.model = None
        self.config = {}
        if args.method == "equip":
            if args.pinn_steps is not None:
                raise ValueError("--pinn-steps requires --method pinn")
            self.model = EQUIP.from_pretrained(args.pretrained, device=self.device)
            self.seed = NATIVE_SEED if args.dataset == "native" else 20261116
            if args.dataset == "diffusionpde" and args.task == "forward":
                self.config = {"guidance": {"pde_weight": 0.003}}
            self.recipe = dict(weights=self.model.manifest["sha256"],
                               overrides=self.config)
        elif args.method == "pinn":
            self.config = pinn.settings(self.family, self.task, args.pinn_config)
            self.steps = self.config["timing_steps" if timing else "steps"] if args.pinn_steps is None else args.pinn_steps
            if self.steps < 1:
                raise ValueError("PINN updates must be positive")
            self.seed = 20261021 + 100000 * FAMILIES.index(self.family)
            self.recipe = dict(settings=self.config, updates=self.steps)
        else:
            raise ValueError(f"Unknown reconstruction method {args.method}")

    def predict(self, rows, coefficients, coords, measurements, *, warmup=False, quick=False,
                after_update=None):
        kwargs = dict(task=self.task, seeds=[self.seed + 1009*int(row) for row in rows],
                      coefficients=coefficients, coordinates=coords, measurements=measurements,
                      resolution=self.resolution)
        if self.model is None:
            u, f = pinn.reconstruct(**kwargs, config=self.config, device=self.device,
                                    steps=2 if warmup or quick else self.steps, after_update=after_update)
            return {"final": (u, f)}
        config = self.config
        if warmup:
            config = dict(diffusion={"steps": 2}, refinement={"updates": 1},
                          guidance=dict(self.config.get("guidance", {}), updates_per_step=1))
        result = self.model.reconstruct(**kwargs, family=self.family, quick_check=quick,
                                        config=config, return_guided=not self.timing)
        if self.timing:
            return {"final": (result.u, result.f)}
        return {"diffusion": (result.u_after_diffusion, result.f_after_diffusion),
                "final": (result.u, result.f)}


def evaluate(args, loader=load):
    if min(args.batch_size, args.cases) < 1:
        raise ValueError("Batch size and case count must be positive")
    if args.quick_check:
        args.cases = 1
    rows, coeff, xy, values, fields, axis = loader(args)
    solver = Reconstructor(args)
    target = int(args.task == "inverse")
    scores = {}
    for start in range(0, len(rows), args.batch_size):
        block = slice(start, start + args.batch_size)
        predictions = solver.predict(rows[block], coeff[block], xy[block], values[block], quick=args.quick_check)
        truth = metrics.reference_grid(fields[block], axis, solver.resolution)
        for stage, pair in predictions.items():
            error = metrics.relative_l2(pair[target].detach().cpu().numpy(), truth[:, target], args.family)
            scores.setdefault(stage, []).append(error)
        del predictions, pair
        print(f"{min(start+args.batch_size,len(rows))}/{len(rows)} cases", flush=True)
    if args.quick_check:
        print("Installation check passed.")
        return
    record = dict(kind="accuracy", dataset=args.dataset, method=args.method, family=args.family,
                  task=args.task, target="uf"[target], resolution=solver.resolution, cases=len(rows),
                  domain="interior" if args.family == "helmholtz" else "full", observations=xy.shape[1],
                  source_grid=len(axis), reference_interpolation="none",
                  cohort=digest(rows, coeff, xy, values, fields), recipe=solver.recipe,
                  relative_l2_percent={k: metrics.summary(v) for k,v in scores.items()})
    name = args.method if args.method == "equip" else f"pinn_{solver.steps}"
    folder = args.output / args.dataset / args.family / args.task
    print(record["relative_l2_percent"])
    metrics.save(folder / f"{name}_{len(rows)}_{solver.resolution}.json", record)


if __name__ == "__main__":
    evaluate(parser().parse_args())
