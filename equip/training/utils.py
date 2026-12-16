"""Shared AdamW loop with deterministic global batches and resumable training."""
import argparse
from contextlib import contextmanager, nullcontext
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

from filelock import FileLock
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
import yaml

from equip.models.diffusion import make_ema, update_ema


def arguments(name):
    parser = argparse.ArgumentParser(description=f"Train EQUIP {name}")
    parser.add_argument("--config", type=Path, default=Path("configs") / f"{name}.yaml")
    parser.add_argument("--data", type=Path, default=Path("data/stationary.h5" if name == "autoencoder"
                                                        else "runs/latents.h5"))
    parser.add_argument("--output", type=Path, default=Path("runs") / name)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true", help="Continue from the output directory's last.pt")
    parser.add_argument("--smoke", action="store_true", help="Exercise one epoch on a small demo dataset")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    tc = cfg["training"]
    if args.smoke:
        tc.update(epochs=1, global_batch=4, microbatch=1, workers=0, validation_per_family=1)
    if any(tc[k] <= 0 for k in ("global_batch", "microbatch", "epochs", "validate_every", "grad_clip",
                                 "validation_per_family", "checkpoint_every_steps", "log_every_steps")):
        parser.error("Batch sizes, epoch count, clipping threshold and intervals must be positive")
    return args, cfg


def atomic_save(path, obj):
    tmp = path.with_suffix(".tmp")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def sha256(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    stream.seek(0)
    return digest.hexdigest()


@contextmanager
def training_session(args, seed):
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device(args.device)
    if device.type == "cuda":
        if world > 1 or device.index is None:
            device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=timedelta(hours=2))
    torch.manual_seed(seed + rank)
    args.output.mkdir(parents=True, exist_ok=True)
    lock = FileLock(args.output / "train.lock", timeout=0) if rank == 0 else nullcontext()
    try:
        with lock:
            if (args.output / "last.pt").exists() != args.resume:
                raise ValueError("Check --resume and the presence of last.pt in the specified output directory")
            if not args.resume and (args.output / "best.pt").exists():
                raise FileExistsError("Choose a fresh output directory for a new training run")
            yield rank, world, device
    finally:
        if world > 1:
            dist.destroy_process_group()


class GlobalBatches:
    """Each training row occurs exactly once per epoch across all ranks."""

    def __init__(self, n, size, rank, world, seed):
        if n < world or size < world:
            raise ValueError("The training set and global batch must each cover all ranks")
        self.n, self.rank, self.world, self.seed = n, rank, world, seed
        self.bounds = list(range(0, n, size)) + [n]
        # Fold very small tails into the last full step. DDP needs a batch on every rank.
        if len(self.bounds) > 2 and n - self.bounds[-2] < world:
            del self.bounds[-2]
        self.steps = len(self.bounds) - 1
        self.epoch = self.cursor = 0

    def __iter__(self):
        rng = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.n, generator=rng)
        for i in range(self.cursor, self.steps):
            lo, hi = self.bounds[i:i+2]
            width, extra = divmod(hi - lo, self.world)
            offset = lo + self.rank * width + min(self.rank, extra)
            yield order[offset:offset + width + int(self.rank < extra)].tolist()

    def __len__(self):
        return self.steps - self.cursor


def learning_rate(cfg, step, steps):
    """Two cosine intervals and a constant tail for the AE. EDM uses a fixed LR."""
    initial = cfg["learning_rate"]
    if "slow_end_epoch" not in cfg:
        return initial
    middle, floor = cfg["slow_end_lr"], cfg["min_learning_rate"]
    a, b = steps * cfg["slow_end_epoch"], steps * cfg["decay_end_epoch"]
    if step >= b:
        return floor
    if step < a:
        start, end, offset, length = initial, middle, step, a
    else:
        start, end, offset, length = middle, floor, step - a, b - a
    return end + (start - end) * 0.5 * (1 + math.cos(math.pi * offset / max(length - 1, 1)))


def select(previous, candidate, field_guard):
    """Minimize the operator error with individual family/channel limits for the AE."""
    if "fields" not in candidate:
        if not previous or candidate["score"] < previous["best"]["score"]:
            return {"best": candidate}
        return previous
    field = min((candidate, previous.get("field", candidate)), key=lambda r: (r["value"], r["epoch"]))
    choices = [field]
    for item in (previous.get("best"), candidate):
        if item and np.all(np.asarray(item["fields"]) <= field_guard * np.maximum(field["fields"], 1e-12)):
            choices.append(item)
    return {"field": field, "best": min(choices, key=lambda r: (r["score"], r["epoch"]))}


def fit(args, config, session, objective, train, validate, metadata, *, use_ema=False):
    """Save both data provenance and optimizer state. Seeds for data sampling depend on row and epoch."""
    rank, world, device = session
    cfg = config["training"]
    objective = objective.to(device)
    model = objective.model
    if world > 1:
        objective = DistributedDataParallel(objective, broadcast_buffers=False,
                                            device_ids=[device.index] if device.type == "cuda" else None)
    ema = make_ema(model) if use_ema else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    sampler = GlobalBatches(len(train), cfg["global_batch"], rank, world, cfg["seed"])
    signature = dict(config=config, dataset_identity=metadata["dataset_identity"], world_size=world,
                     autoencoder_sha256=metadata.get("autoencoder_sha256"), smoke=args.smoke)
    epoch, cursor, selection, partial = 0, 0, {}, 0.0
    last = args.output / "last.pt"
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Resume requires matching data, model, training settings and process count")
        epoch, cursor, selection = state["epoch"], state["cursor"], state["selection"]
        model.load_state_dict(state["model"])
        if ema is not None:
            ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        saved = state["ranks"][rank]
        torch.set_rng_state(saved["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        partial = saved["partial"]
        del state

    def checkpoint():
        local = dict(cpu_rng=torch.get_rng_state(), partial=partial,
                     cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
        ranks = [local]
        if world > 1:
            ranks = [None] * world
            dist.all_gather_object(ranks, local)
        if rank == 0:
            atomic_save(last, dict(signature=signature, model=model.state_dict(), optimizer=optimizer.state_dict(),
                                   ema=ema.state_dict() if ema is not None else None, epoch=epoch, cursor=cursor,
                                   selection=selection, ranks=ranks))

    def publish_best():
        if rank == 0 and selection:
            chosen = args.output / f"epoch_{selection['best']['epoch']:04d}.pt"
            target = args.output / "best.pt"
            tmp = target.with_suffix(".tmp")
            shutil.copyfile(chosen, tmp)
            os.replace(tmp, target)

    if args.resume:
        # Also repairs a stop between committing last.pt and updating best.pt.
        publish_best()
    else:
        checkpoint()
    while epoch < cfg["epochs"]:
        started = time.monotonic()
        sampler.epoch, sampler.cursor = epoch, cursor
        train.epoch = epoch
        loader = DataLoader(train, batch_sampler=sampler, num_workers=cfg["workers"],
                            pin_memory=device.type == "cuda", multiprocessing_context="spawn" if cfg["workers"] else None,
                            generator=torch.Generator().manual_seed(cfg["seed"] + epoch))
        model.train()
        for batch in loader:
            step = epoch * sampler.steps + cursor
            lr = learning_rate(cfg, step, sampler.steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            count = len(batch["coefficients"])
            global_count = sampler.bounds[cursor + 1] - sampler.bounds[cursor]
            for start in range(0, count, cfg["microbatch"]):
                end = min(start + cfg["microbatch"], count)
                inputs = {k: v[start:end].to(device, non_blocking=True) for k, v in batch.items()}
                sync = objective.no_sync() if world > 1 and end < count else nullcontext()
                with sync:
                    loss = objective(inputs, step)
                    # DDP averages across processes, even on an uneven final batch.
                    (loss * ((end - start) * world / global_count)).backward()
                partial += float(loss.detach()) * (end - start)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            if ema is not None:
                update_ema(ema, model)
            cursor += 1
            if (step + 1) % cfg["checkpoint_every_steps"] == 0:
                checkpoint()
            if rank == 0 and (step + 1) % cfg["log_every_steps"] == 0:
                print(f"Epoch {epoch+1}, update {cursor}/{sampler.steps}, LR {lr:.5g}", flush=True)

        total = torch.tensor(partial, dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(total)
        epoch += 1
        cursor, partial = 0, 0.0
        previous = selection
        if rank == 0:
            print(f"Epoch {epoch}/{cfg['epochs']}: loss {float(total)/len(train):.7g}, "
                  f"{time.monotonic()-started:.1f} s training", flush=True)
            if epoch == 1 or epoch % cfg["validate_every"] == 0 or epoch == cfg["epochs"]:
                evaluated = ema if use_ema else model
                evaluated.eval()
                metrics = validate(evaluated, device)
                if not math.isfinite(metrics["score"]):
                    raise FloatingPointError("Nonfinite validation loss")
                selected = select(selection, dict(epoch=epoch, **metrics), cfg.get("field_guard"))
                if selected["best"]["epoch"] == epoch or selected.get("field", {}).get("epoch") == epoch:
                    atomic_save(args.output / f"epoch_{epoch:04d}.pt",
                                dict(**metadata, epoch=epoch, weights=evaluated.state_dict(), validation=metrics))
                selection = selected
                print(f"Validation {json.dumps(metrics)}. Selected epoch {selection['best']['epoch']}", flush=True)
        checkpoint()
        if selection.get("best") != previous.get("best"):
            publish_best()
    train.close()
