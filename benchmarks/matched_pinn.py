"""Report time-matched and fixed-update PINN endpoints from one optimization."""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import statistics
import time

import torch

from . import metrics, pinn


def target_budget(report):
    """Reject stale grids and unsuccessful timing trials before any fitting."""
    if (report.get("kind") != "timing" or report.get("method") != "equip"
            or report.get("dataset") != "diffusionpde"
            or report.get("resolution") != metrics.EXTERNAL_GRID
            or report.get("source_grid") != metrics.EXTERNAL_GRID
            or report.get("observations") != 500 or len(report.get("trials", [])) != 1):
        raise ValueError("Provide one EQUIP timing report for the external cohort at its source resolution")
    trial = report["trials"][0]
    if trial.get("status") != "complete":
        raise ValueError("Time matching requires a complete in-budget EQUIP trial")
    size, target = trial["batch_size"], trial["median_batch_seconds"]
    if (not 1 <= size <= report["cases"] <= 1000 or report["cases"] % size
            or not math.isfinite(target) or target <= 0):
        raise ValueError("Invalid reference batch size or timing")
    return size, target


def check_reference(report, args, size, cohort, gpu_name, limit):
    expected = dict(family=args.family, task=args.task, cases=args.cases, cohort=cohort,
                    device=gpu_name, requested_limit_bytes=args.memory_limit_bytes,
                    effective_limit_bytes=limit)
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f"EQUIP and PINN differ in {key}")
    # Allow the fixed run and other solvers to proceed when EQUIP cannot fit this shape.
    if (report.get("method") == "equip" and report.get("resolution") == metrics.EXTERNAL_GRID
            and len(report.get("trials", [])) == 1 and report["trials"][0]["batch_size"] == size
            and report["trials"][0]["status"] in ("out_of_memory", "over_limit")):
        return None
    batch, seconds = target_budget(report)
    if batch != size:
        raise ValueError("Batch sizes differ from the EQUIP reference")
    return seconds


def readout_cost(solver, size):
    """Reserve time for a complete grid evaluation and host transfer."""
    net = pinn.ParallelPINN(list(range(size)), solver.config, solver.device)
    net.grid(solver.resolution)
    torch.cuda.synchronize(solver.device)
    start = time.perf_counter()
    tuple(t.cpu() for t in net.grid(solver.resolution))
    torch.cuda.synchronize(solver.device)
    return time.perf_counter() - start


@dataclass
class Snapshot:
    fields: tuple
    updates: int
    seconds: float


def fit_batch(solver, block, target, reserve):
    """Sample the live model once and keep its optimizer and collocation stream."""
    snapshot = None
    extra_readout = 0.

    def observe(step, model):
        nonlocal snapshot, extra_readout
        if snapshot is not None or step == solver.steps:
            return
        # The finite-parameter check already synchronizes each optimizer update.
        if time.perf_counter() - start + reserve < target:
            return
        torch.cuda.synchronize(solver.device)
        read_start = time.perf_counter()
        with torch.no_grad():
            pair = tuple(t.detach().cpu() for t in model.grid(solver.resolution))
        torch.cuda.synchronize(solver.device)
        end = time.perf_counter()
        extra_readout = end - read_start
        snapshot = Snapshot(pair, step, end - start)

    torch.cuda.synchronize(solver.device)
    start = time.perf_counter()
    result = solver.predict(*block, after_update=observe)
    pair = tuple(field.detach().cpu() for field in result["final"])
    torch.cuda.synchronize(solver.device)
    elapsed = time.perf_counter() - start - extra_readout
    final = Snapshot(pair, solver.steps, elapsed)
    if snapshot is None and elapsed >= target:
        snapshot = final
    return snapshot, final


def comparison(target, reserve, final_errors, matched_errors, snapshots):
    """Report unique cases. Keep batches that finished early out of matched means."""
    fixed = metrics.summary(final_errors)
    observed = [s for s in snapshots if s is not None]
    result = dict(target_batch_seconds=target, readout_reserve_seconds=reserve,
                  fixed_relative_l2_percent=fixed,
                  matched_cases=sum(len(e) for e in matched_errors),
                  batches_before_target=len(snapshots)-len(observed))
    if observed:
        updates, times = zip(*observed)
        paired = [error for error, outcome in zip(final_errors, snapshots) if outcome is not None]
        result.update(matched_relative_l2_percent=metrics.summary(matched_errors),
                      fixed_on_matched_cases_percent=metrics.summary(paired),
                      median_updates=statistics.median(updates), min_updates=min(updates),
                      max_updates=max(updates), median_batch_seconds=statistics.median(times),
                      max_time_difference_s=max(abs(t-target) for t in times))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing", type=Path, required=True, help="One completed EQUIP timing JSON")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pinn-config", type=Path, default=Path("configs/pinn.yaml"))
    parser.add_argument("--pinn-steps", "--max-steps", type=int, help="Fixed update count for the final fit")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    reference = json.loads(args.timing.read_text(encoding="utf-8"))
    size, _ = target_budget(reference)
    args.method, args.match_equip = "pinn", True
    args.dataset, args.cases = reference["dataset"], reference["cases"]
    args.family, args.task = reference["family"], reference["task"]
    args.memory_limit_bytes = reference["requested_limit_bytes"]
    from .timing import run_size
    run_size(args, size, reference=reference)


if __name__ == "__main__":
    main()
