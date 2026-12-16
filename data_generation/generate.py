"""Generate stationary fields with a single HDF5 writer and independent CPU solvers."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import json
import multiprocessing
import os
from pathlib import Path

import h5py
import numpy as np
import yaml

from .coefficients import COEFFICIENT_NAMES, FAMILIES, plan, vector
from .forcing import forcing_grid, forcing_points, source_coefficients
from .solvers import finite_difference as fd, spectral
from .validation import audit, differences, interpolation_error, query_points


METADATA = ("family_id", "operator_id", "source_id", "source_seed", "evaluation_protocol",
            "split", "audit_required")
AXIS = np.linspace(0., 1., 256)


def solve_row(case, config, smoke):
    source = source_coefficients(case["source_seed"])
    points = query_points(case["source_seed"])
    if case["family"] in FAMILIES[:2]:
        levels = [128, 256] if smoke else config["spectral_modes"]
        coarse, fine = [spectral.solve(case, source, m) for m in levels[-2:]]
        previous = spectral.evaluate(coarse, points)
        values = spectral.evaluate(fine, points)
        grid = spectral.solution_grid(fine, AXIS)
    else:
        levels = [33, 65] if smoke else config["fd_nodes"]
        last = None
        for nodes in levels:
            coarse = last
            last = fd.solve(case, source, nodes, initial=last)
        _, previous = fd.interpolate(coarse, points, AXIS)
        grid, values = fd.interpolate(last, points, AXIS)

    if not np.isfinite(grid).all() or np.max(np.abs(np.r_[grid[[0,-1]], grid[:,[0,-1]].T])) > 1e-10:
        raise ValueError(f"Invalid Dirichlet solution at row {case['row']}")
    grid[[0,-1], :] = 0.
    grid[:, [0,-1]] = 0.
    f = forcing_grid(source, AXIS)
    f_points = forcing_points(source, points)
    if case["family"] == "helmholtz":
        f[[0,-1], :] = 0.
        f[:, [0,-1]] = 0.
        f_points[np.any((points == 0.) | (points == 1.), axis=1)] = 0.
    fields = np.stack((grid, f)).astype(np.float32)
    errors = np.stack((differences(previous, values), interpolation_error(fields[0], AXIS, points, values)))
    output = {"fields": fields, "relative_changes": errors}
    for name, ids in (("query", slice(0, 1024)), ("audit", slice(1024, None))):
        output[name + "_coords"] = points[ids].astype(np.float32)
        output[name + "_values"] = np.column_stack((values[ids, 0], f_points[ids])).astype(np.float32)
        output[name + "_gradients"] = values[ids, 1:3].astype(np.float32)
    if not all(np.isfinite(v).all() for v in output.values()):
        raise ValueError(f"Nonfinite result at row {case['row']}")
    return output


def audit_row(case, values, config):
    source = source_coefficients(case["source_seed"])
    return audit(case, source, query_points(case["source_seed"]), values, config)


def schedule(pool, function, tasks, limit):
    """Bound the number of uncommitted fields even for large archives."""
    pending = {}
    source = iter(tasks)
    while True:
        while len(pending) < limit:
            arguments = next(source, None)
            if arguments is None:
                break
            pending[pool.submit(function, *arguments)] = arguments[0]["row"]
        if not pending:
            return
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for job in done:
            row = pending.pop(job)
            try:
                yield row, job.result()
            except Exception as error:
                raise RuntimeError(f"Generation failed at row {row}. Retry with the same plan.") from error


def create(handle, rows, cfg, identity, smoke):
    n = len(rows)
    handle.attrs.update(identity_sha256=identity, finalized=False, smoke=smoke,
                        config_json=json.dumps(cfg, sort_keys=True),
                        families=json.dumps(FAMILIES), coefficient_names=json.dumps(COEFFICIENT_NAMES))
    handle.create_dataset("grid_axis", data=AXIS)
    for key in METADATA:
        handle.create_dataset(key, data=[case[key] for case in rows])
    handle.create_dataset("coefficients", data=[vector(case) for case in rows], dtype="f8")
    handle.create_dataset("fields", shape=(n, 2, 256, 256), chunks=(1, 2, 256, 256),
                          dtype="f4", fletcher32=True)
    for name, count in (("query", 1024), ("audit", 512)):
        for channel in ("coords", "values", "gradients"):
            handle.create_dataset(f"{name}_{channel}", shape=(n, count, 2), chunks=(1, count, 2),
                                  dtype="f4", fletcher32=True)
    handle.create_dataset("relative_changes", shape=(n, 2, 2), dtype="f8", fillvalue=np.nan)
    handle.create_dataset("fem_errors", shape=(n, 2), dtype="f8", fillvalue=np.nan)
    handle.create_dataset("query_mean_square", shape=(n, 4), dtype="f8")
    for key in ("generated", "audit_passed", "complete"):
        handle.create_dataset(key, shape=(n,), dtype=bool, fillvalue=False)
    for name in ("scales", "gradient_scales"):
        handle.create_dataset(name, shape=(6, 2), dtype="f8")
    handle.flush()


def audit_tasks(handle, rows, validation):
    for i in np.flatnonzero(~handle["complete"][:]):
        data = np.vstack([np.column_stack((handle[name + "_values"][i, :, 0],
                                          handle[name + "_gradients"][i])) for name in ("query", "audit")])
        yield rows[i], data, validation


def finalize(handle):
    if not handle["complete"][:].all() or not handle["generated"][:].all():
        raise RuntimeError("The dataset has unfinished cases")
    if np.any(handle["audit_required"][:] & ~handle["audit_passed"][:]):
        raise RuntimeError("Unfinished preselected reference audits")
    energies = handle["query_mean_square"][:]
    family = handle["family_id"][:]
    train = handle["split"][:] == 0
    scales = np.stack([np.sqrt(energies[train & (family == fid)].mean(axis=0)) for fid in range(6)])
    if np.any(scales <= 0.) or not np.isfinite(scales).all():
        raise ValueError("Invalid training scales")
    handle["scales"][:] = scales[:, :2]
    handle["gradient_scales"][:] = scales[:, 2:]
    handle.flush()
    handle.attrs["finalized"] = True
    handle.flush()


def generate(handle, rows, config, smoke, workers, audit_workers):
    tolerance = np.array([config["field_tolerance"], config["gradient_tolerance"]])
    ctx = multiprocessing.get_context("spawn")
    todo = np.flatnonzero(~handle["generated"][:])
    tasks = ((rows[i], config, smoke) for i in todo)
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        for done, (i, result) in enumerate(schedule(pool, solve_row, tasks, workers*2), 1):
            for name, array in result.items():
                handle[name][i] = array
            queries = np.column_stack((result["query_values"], result["query_gradients"]))
            handle["query_mean_square"][i] = np.mean(queries.astype(np.float64)**2, axis=0)
            handle.flush()
            needs_audit = rows[i]["audit_required"] or np.any(result["relative_changes"] > tolerance)
            handle["complete"][i] = smoke or not needs_audit
            handle["generated"][i] = True
            handle.flush()
            if done % 100 == 0 or done == len(todo):
                print(f"Generated {done}/{len(todo)} pending cases", flush=True)
    pending = int(np.sum(~handle["complete"][:]))
    with ProcessPoolExecutor(audit_workers, mp_context=ctx) as pool:
        tasks = audit_tasks(handle, rows, config)
        for done, (i, errors) in enumerate(schedule(pool, audit_row, tasks, audit_workers*2), 1):
            handle["fem_errors"][i] = errors
            handle["audit_passed"][i] = True
            handle.flush()
            handle["complete"][i] = True
            handle.flush()
            print(f"Reference check {done}/{pending} passed at row {i}", flush=True)
    finalize(handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/dataset.yaml"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--audit-workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true", help="18 reduced-resolution solver checks")
    parser.add_argument("--plan-only", action="store_true", help="Print quotas without solving or writing")
    args = parser.parse_args()
    if min(args.workers, args.audit_workers) < 1:
        parser.error("Worker counts must be positive")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    rows = plan(cfg, args.smoke)
    for family in FAMILIES:
        group = [r for r in rows if r["family"] == family]
        print(f"{family}: total={len(group)}, isotropic={sum(r['ax']==r['ay'] for r in group)}, "
              f"fixed={sum(r['evaluation_protocol'] for r in group)}", flush=True)
    if args.plan_only:
        return
    path = args.output or Path("data/smoke.h5" if args.smoke else "data/stationary.h5")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Each worker does its own solve. Avoid nested process and BLAS parallelism.
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"
    identity = hashlib.sha256(json.dumps([cfg, args.smoke], sort_keys=True).encode())
    for file in sorted(Path(__file__).parent.rglob("*.py")):
        identity.update(file.read_bytes().replace(b"\r\n", b"\n"))
    with h5py.File(path, "r+" if path.exists() else "x") as handle:
        if "identity_sha256" not in handle.attrs and not len(handle) and not len(handle.attrs):
            create(handle, rows, cfg, identity.hexdigest(), args.smoke)
        if handle.attrs.get("identity_sha256") != identity.hexdigest():
            raise ValueError("Output belongs to a different generation plan. Choose another path.")
        if not handle.attrs["finalized"]:
            generate(handle, rows, cfg["validation"], args.smoke, args.workers, args.audit_workers)
    print(f"Finalized {path} (smoke={args.smoke})")


if __name__ == "__main__":
    main()
