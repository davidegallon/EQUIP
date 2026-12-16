"""Median synchronized GPU batch latency and sampled device occupancy."""
from pathlib import Path
import json
import math
import multiprocessing
import statistics
import time

import torch

from . import diffusionpde, matched_pinn, metrics
from .memory import DeviceMemory, MemoryLimitExceeded
from .native import Reconstructor, digest, parser


DEFAULT_LIMIT_BYTES = 25 * 2**30
EXTERNAL_METHODS = ("fundps", "diffusionpde")


def workload(args, size):
    """Use a short latency cohort and a larger throughput cohort by default."""
    count = args.cases if args.cases is not None else (10 if size <= 10 else 100)
    if not 1 <= size <= count <= 1000 or count % size:
        raise ValueError("Batch sizes must divide the case count, which must be in [1,1000]")
    repeats = 2 if size == count == 10 else 1
    return count, repeats


def batch_statistics(seconds, batch_size):
    if not seconds or any(not math.isfinite(t) or t <= 0 for t in seconds):
        raise ValueError("Expected finite positive batch times")
    count = len(seconds) * batch_size
    total = sum(seconds)
    return dict(batches=len(seconds), timed_cases=count, seconds=total,
                median_batch_seconds=statistics.median(seconds),
                seconds_per_case=total / count, cases_per_second=count / total)


def deliver(solver, inputs, warmup=False):
    """Materialize both fields on the host. Include this transfer in the timer."""
    pair = solver.predict(*inputs, warmup=warmup)["final"]
    return tuple(value.detach().cpu() for value in pair)


def check_output(pair, size):
    if len(pair) != 2 or any(value.shape != (size, metrics.EXTERNAL_GRID, metrics.EXTERNAL_GRID)
                             or not torch.isfinite(value).all() for value in pair):
        raise ValueError("A solver failed to deliver two finite output grids per case")


def trial(solver, inputs, size, repeats, memory, *, target=None, truth=None):
    """Time one shape. Scoring happens only after a complete batch has returned."""
    device = solver.device
    warm = tuple(data[:size] for data in inputs)
    check_output(deliver(solver, warm, warmup=True), size)
    reserve = matched_pinn.readout_cost(solver, size) if target is not None else None
    torch.cuda.synchronize(device)
    memory.sample()
    seconds = []
    fixed_errors, matched_errors, snapshots = [], [], []
    for repeat in range(repeats):
        for offset in range(0, len(inputs[0]), size):
            block = tuple(data[offset:offset+size] for data in inputs)
            if target is None:
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                pair = deliver(solver, block)
                torch.cuda.synchronize(device)
                seconds.append(time.perf_counter() - start)
            else:
                matched, final = matched_pinn.fit_batch(solver, block, target, reserve)
                pair = final.fields
                seconds.append(final.seconds)
                if matched is not None:
                    check_output(matched.fields, size)
            memory.sample()
            check_output(pair, size)
            # Duplicate passes measure latency, but each record counts once for errors.
            if target is not None and repeat == 0:
                channel = int(solver.task == "inverse")
                reference = truth[offset:offset+size, channel]
                fixed_errors.append(metrics.relative_l2(pair[channel].numpy(), reference, solver.family))
                snapshots.append(None if matched is None else (matched.updates, matched.seconds))
                if matched is not None:
                    matched_errors.append(metrics.relative_l2(
                        matched.fields[channel].numpy(), reference, solver.family))
            del pair
    stats = batch_statistics(seconds, size)
    if target is not None:
        stats["comparison"] = matched_pinn.comparison(
            target, reserve, fixed_errors, matched_errors, snapshots)
    return stats


def report_path(args, name, size):
    folder = args.output / "timing" / args.dataset / args.family / args.task
    return folder / f"{name}_{args.cases}_{metrics.EXTERNAL_GRID}_b{size}_{args.memory_limit_bytes}.json"


def run_size(args, size, reference=None):
    args.cases, repeats = workload(args, size)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for GPU timing")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    args.device = str(device)
    torch.set_num_threads(2)
    rows, coeff, xy, values, fields, axis = diffusionpde.load(args)
    cohort = digest(rows, coeff, xy, values, fields)
    capacity = torch.cuda.get_device_properties(device).total_memory
    limit = min(args.memory_limit_bytes, capacity)
    target = None
    if args.match_equip:
        if reference is None:
            path = report_path(args, "equip", size)
            if not path.is_file():
                raise FileNotFoundError(f"Run EQUIP timing first for this cohort and batch size: {path}")
            reference = json.loads(path.read_text(encoding="utf-8"))
        target = matched_pinn.check_reference(
            reference, args, size, cohort, torch.cuda.get_device_name(device), limit)
    memory = DeviceMemory(device, limit)
    recipe = {}
    trial_result = dict(batch_size=size, repeats=repeats)
    name = args.method
    torch.cuda.reset_peak_memory_stats(device)
    try:
        with memory:
            if args.method in EXTERNAL_METHODS:
                from .external_timing import ExternalTiming
                solver = ExternalTiming(args, len(axis))
            else:
                solver = Reconstructor(args, timing=True)
            recipe = solver.recipe
            if args.method == "pinn":
                name = f"pinn_{solver.steps}"
            stats = trial(solver, (rows, coeff, xy, values), size, repeats, memory,
                          target=target, truth=fields if target is not None else None)
        trial_result.update(status="complete", **stats)
    except MemoryLimitExceeded:
        trial_result.update(status="over_limit")
    except torch.cuda.OutOfMemoryError:
        trial_result.update(status="out_of_memory")
    trial_result.update(peak_device_bytes=memory.peak_bytes,
                        peak_device_gib=memory.peak_bytes / 2**30,
                        peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                        peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30)
    results = dict(kind="timing", dataset=args.dataset, cases=len(rows), cohort=cohort,
                   family=args.family, task=args.task, method=args.method, recipe=recipe,
                   source_grid=len(axis), resolution=metrics.EXTERNAL_GRID, observations=xy.shape[1],
                   device=torch.cuda.get_device_name(device), device_uuid=memory.uuid,
                   device_bytes=capacity, requested_limit_bytes=args.memory_limit_bytes,
                   effective_limit_bytes=limit, nvml_interval_ms=1000 * memory.sample_interval_s,
                   torch_version=str(torch.__version__), cuda=torch.version.cuda, trials=[trial_result])
    if args.match_equip:
        results["equip_reference"] = dict(recipe=reference["recipe"], device_uuid=reference["device_uuid"],
                                          target_seconds=target, status=reference["trials"][0]["status"])
        if target is not None:
            name += "_paired"
    path = report_path(args, name, size)
    print(trial_result, flush=True)
    metrics.save(path, results)


def main():
    p = parser(external=True, timing=True)
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 2, 5, 10, 20, 50, 100])
    p.add_argument("--match-equip", action="store_true",
                   help="Capture an intermediate prediction at the corresponding EQUIP time during the PINN fit")
    p.add_argument("--memory-limit-bytes", type=int, default=DEFAULT_LIMIT_BYTES)
    p.add_argument("--external-root", type=Path, help="Local sampler checkout for FunDPS or DiffusionPDE")
    p.add_argument("--checkpoint", type=Path, help="Trusted external sampler checkpoint")
    p.add_argument("--trust-external-code", action="store_true",
                   help="Allow local third-party code and pickle execution for this method")
    args = p.parse_args()
    if args.method in EXTERNAL_METHODS:
        if not args.external_root or not args.trust_external_code:
            p.error("External methods need --external-root and --trust-external-code")
        if args.method == "diffusionpde" and args.family != "poisson":
            p.error("The DiffusionPDE timing adapter supports Poisson only")
    if args.match_equip and args.method != "pinn":
        p.error("--match-equip requires --method pinn")
    if args.method != "pinn" and args.pinn_steps is not None:
        p.error("--pinn-steps requires --method pinn")
    if args.memory_limit_bytes <= 0:
        p.error("--memory-limit-bytes must be positive")
    if len(set(args.batch_sizes)) != len(args.batch_sizes):
        p.error("Choose distinct batch sizes")
    try:
        for size in args.batch_sizes:
            workload(args, size)
    except ValueError as exc:
        p.error(str(exc))
    # Each shape gets a fresh CUDA context and independent device-memory history.
    if len(args.batch_sizes) == 1:
        run_size(args, args.batch_sizes[0])
        return
    context = multiprocessing.get_context("spawn")
    for size in args.batch_sizes:
        worker = context.Process(target=run_size, args=(args, size))
        worker.start()
        worker.join()
        if worker.exitcode:
            raise SystemExit(f"Timing worker for batch {size} exited with code {worker.exitcode}")


if __name__ == "__main__":
    main()
