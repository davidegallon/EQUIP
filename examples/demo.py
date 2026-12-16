"""Sparse reconstruction, followed by scoring and visualization on a held-out grid."""
import argparse
from pathlib import Path

import numpy as np
import torch

from equip import EQUIP


ROOT = Path(__file__).resolve().parents[1]


def plot(case, prediction, family, task, path):
    import matplotlib.pyplot as plt

    forward = task == "forward"
    observed, recovered = ("f", "u") if forward else ("u", "f")
    xy = case["xy"]
    target = case[recovered]
    estimate = getattr(prediction, recovered).cpu().numpy()
    fields = [getattr(prediction, observed).cpu().numpy(), target, estimate, np.abs(target - estimate)]
    labels = [f"Estimated {observed}", f"Reference {recovered}", f"Estimated {recovered}", "Absolute error"]
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.5), layout="constrained")
    sensor = axes[0].scatter(*xy.T, c=case["values"], cmap="RdBu_r", s=7)
    axes[0].set_title(f"500 measurements of {observed}")
    bound = max(float(np.max(np.abs(x))) for x in fields[1:3])
    source_limit = float(max(np.max(np.abs(case["values"])), np.max(np.abs(fields[0]))))
    sensor.set_clim(-source_limit, source_limit)
    fig.colorbar(sensor, ax=axes[0], location="bottom", shrink=.85)
    for i, (axis, data, name) in enumerate(zip(axes[1:], fields, labels)):
        limit = source_limit if i == 0 else bound
        style = dict(cmap="magma", vmin=0) if i == 3 else dict(cmap="RdBu_r", vmin=-limit, vmax=limit)
        image = axis.imshow(data.T, origin="lower", extent=(0, 1, 0, 1), **style)
        axis.set_title(name)
        fig.colorbar(image, ax=axis, location="bottom", shrink=.85)
    for axis in axes:
        axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="x", aspect="equal")
    axes[0].set_ylabel("y")
    fig.suptitle(f"{family.title()} · {task} reconstruction")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(family, task):
    parser = argparse.ArgumentParser(description=__doc__)
    default_bundle = ROOT / "pretrained" if (ROOT / "pretrained").is_dir() else Path("pretrained")
    parser.add_argument("--pretrained", type=Path, default=default_bundle)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("results") / "examples")
    parser.add_argument("--quick-check", action="store_true", help="Short installation check")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    solver = EQUIP.from_pretrained(args.pretrained, device=args.device)
    with np.load(Path(__file__).with_name(family + ".npz"), allow_pickle=False) as case:
        result = solver.reconstruct(family=family, task=task, coefficients=case["coefficients"],
                                    coordinates=case["xy"], measurements=case["values"],
                                    seeds=[args.seed], resolution=256, quick_check=args.quick_check)
        if args.quick_check:
            print(f"{family} {task}: execution check passed, returned u and f on {tuple(result.u.shape)}.")
            return
        target = "u" if task == "forward" else "f"
        subset = np.s_[1:-1, 1:-1] if family == "helmholtz" else np.s_[:, :]
        truth = case[target][subset]
        estimate = getattr(result, target).cpu().numpy()[subset]
        error = np.linalg.norm(estimate - truth) / np.linalg.norm(truth)
        print(f"Relative L2 error in {target}: {error:.3%}")
        args.output.mkdir(parents=True, exist_ok=True)
        path = args.output / f"{family}_{task}.png"
        plot(case, result, family, task, path)
        print(f"Saved {path}")
