"""Print aggregate accuracy, matched-time and CUDA performance tables."""
import argparse
import json
from pathlib import Path


METHODS = {"equip": "EQUIP", "pinn": "PINN", "fundps": "FunDPS", "diffusionpde": "DiffusionPDE"}


def summarize(directory):
    accuracy, timing, matched, paired = [], [], [], []
    for path in sorted(directory.rglob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        kind = record.get("kind") if isinstance(record, dict) else None
        if kind not in ("accuracy", "timing", "matched_time"):
            continue
        method = METHODS[record["method"]]
        updates = record.get("recipe", {}).get("updates")
        if updates is not None:
            method += f" {updates}"
        common = [record["dataset"], record["family"], record["task"], method,
                  str(record["cases"]), str(record["resolution"]), record["cohort"][:12]]
        if kind == "accuracy":
            for stage, stats in record["relative_l2_percent"].items():
                accuracy.append(common + [stage] + [f"{stats[k]:.3f}" for k in ("mean","median","p95","worst")])
        elif kind == "matched_time":
            matched.append(common + [str(record["batch_size"]), f"{record['target_batch_seconds']:.4f}",
                           f"{record['median_batch_seconds']:.4f}", str(record["median_updates"]),
                           str(record["batches_at_step_limit"]), f"{record['relative_l2_percent']['mean']:.3f}"])
        else:
            for run in record["trials"]:
                status = run.get("status", "out_of_memory" if run.get("out_of_memory") else "complete")
                limit = record.get("effective_limit_bytes")
                row = common + [record["device"], str(run["batch_size"]), status,
                                f"{limit / 2**30:.3f}" if limit else "—"]
                for key in ("median_batch_seconds", "cases_per_second", "peak_device_gib",
                            "peak_allocated_gib", "peak_reserved_gib"):
                    row.append(f"{run[key]:.4f}" if key in run else "—")
                timing.append(row)
                comparison = run.get("comparison")
                if comparison:
                    matched_count = comparison["matched_cases"]
                    pair = common + [str(run["batch_size"]), str(matched_count),
                                     f"{comparison['target_batch_seconds']:.4f}"]
                    if matched_count:
                        pair += [f"{comparison['median_batch_seconds']:.4f}", str(comparison["median_updates"]),
                                 f"{comparison['matched_relative_l2_percent']['mean']:.3f}",
                                 f"{comparison['fixed_on_matched_cases_percent']['mean']:.3f}"]
                    else:
                        pair += ["n/a"] * 4
                    paired.append(pair + [f"{comparison['fixed_relative_l2_percent']['mean']:.3f}"])
    if not accuracy and not timing and not matched:
        raise SystemExit(f"No benchmark summaries in {directory}")
    common_header = ["Data", "Family", "Task", "Method", "Cases", "Grid", "Cohort"]
    for title, extra, records in (
        ("Target relative L2 (%)", ["Stage", "Mean", "Median", "P95", "Worst"], accuracy),
        ("CUDA performance", ["GPU", "Batch", "Status", "Limit GiB", "Median s/batch", "cases/s",
                              "NVML GiB", "Allocated GiB", "Reserved GiB"], timing),
        ("PINN endpoints from one fit", ["Batch", "Matched cases", "Target s", "Matched s",
            "Median updates", "Matched L2 %", "Fixed L2 % on matched cases", "Fixed L2 % on all cases"], paired),
        ("Matched-time PINN", ["Batch", "Target s", "Median s", "Median updates", "Capped batches",
                               "Mean L2 %"], matched),
    ):
        if records:
            columns = common_header + extra
            print(f"## {title}\n")
            for row in [columns, ["---"]*len(columns), *records]:
                print("| " + " | ".join(row) + " |")
            print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path("results"))
    summarize(parser.parse_args().directory)
