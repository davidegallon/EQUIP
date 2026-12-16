"""Timing adapters for trusted local FunDPS and DiffusionPDE installations.

Both samplers see only a single channel of sparse readings. Their native
layout is [a, u] in (y, x) order, with a = -f. Dense references never enter
this module. Run each method in a fresh process in its own environment.
"""
from contextlib import contextmanager
import hashlib
import io
from pathlib import Path
import pickle
import sys

import numpy as np
import torch
import yaml

from .metrics import EXTERNAL_GRID


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _LocalUnpickler(pickle.Unpickler):
    """Keep PyTorch storages on CPU while extracting the trusted EMA."""

    def find_class(self, module, name):
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return lambda raw: torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
        return super().find_class(module, name)


def _ema(path, device):
    with path.open("rb") as stream:
        model = _LocalUnpickler(stream).load()["ema"]
    if model.img_channels != 2:
        raise ValueError("Expected a two-channel external checkpoint")
    return model.eval().requires_grad_(False).to(device)


@contextmanager
def _checkout(root):
    # Imports and pickle loading both execute user-supplied code.
    path = str(root)
    sys.path.insert(0, path)
    try:
        yield
    finally:
        sys.path.remove(path)


def _sensors(coords, measurements, count, size, channel, device):
    """Map sensor locations to exact source-grid nodes before reconstruction."""
    xy = np.asarray(coords, dtype=np.float64)
    values = np.asarray(measurements)
    if (xy.shape != (count, 500, 2) or values.shape != (count, 500)
            or not np.isfinite(xy).all() or not np.isfinite(values).all()
            or np.any((xy < 0) | (xy > 1))):
        raise ValueError("Expected 500 finite sparse readings per case on the unit square")
    locations = xy * (size - 1)
    nodes = np.rint(locations).astype(np.int64)
    if not np.allclose(nodes, locations, rtol=0, atol=1e-4):
        raise ValueError("Every external sensor must coincide with a source-grid node")
    indices = nodes[..., 1] * size + nodes[..., 0]
    if np.any(np.diff(np.sort(indices, axis=1), axis=1) == 0):
        raise ValueError("Duplicate sensor location within a case")
    return (torch.as_tensor(indices, dtype=torch.long, device=device),
            torch.as_tensor(values if channel else -values, dtype=torch.float64, device=device))


def _seed(row, family, channel):
    parts = [20261104, int(family == "helmholtz"), int(row), int(channel == 0)]
    return int(np.random.SeedSequence(parts).generate_state(1)[0])


class ExternalTiming:
    """Single-field conditional inference on the released sensor grid."""

    resolution = EXTERNAL_GRID

    def __init__(self, args, source_size):
        if not getattr(args, "trust_external_code", False):
            raise ValueError("Local imports and pickled weights can execute arbitrary code. "
                             "Use --trust-external-code only with a trusted checkout and checkpoint.")
        if args.external_root is None or not Path(args.external_root).is_dir():
            raise ValueError("Provide the installed sampler checkout with --external-root")
        if args.method not in ("fundps", "diffusionpde"):
            raise ValueError("Unknown external timing method")
        if args.family not in ("poisson", "helmholtz") or args.task not in ("forward", "inverse"):
            raise ValueError("External timing requires a Poisson or Helmholtz reconstruction")
        if args.method == "diffusionpde" and args.family != "poisson":
            raise ValueError("The DiffusionPDE timing adapter supports Poisson only")
        if source_size != self.resolution:
            raise ValueError(f"Expected a {self.resolution} × {self.resolution} external grid")
        self.device = torch.device(args.device)
        self.family = args.family
        self.channel = int(args.task == "inverse")
        self.size = self.resolution
        self.root = Path(args.external_root).resolve()
        implementation = _FunDPS if args.method == "fundps" else _DiffusionPDE
        with _checkout(self.root):
            self.sampler = implementation(args, self.root, self.size, self.device, self.channel)
        self.recipe = dict(self.sampler.recipe, source_size=self.size, output_size=self.resolution,
                           output_resampling="none",
                           seed_base=20261104, readings=500, draws=1)

    @torch.enable_grad()
    def predict(self, rows, coefficients, coords, measurements, warmup=False):
        count = len(rows)
        expected = np.array([1., 1., 0., 0., -float(self.family == "helmholtz"), 0., 0.])
        if (not count or np.shape(coefficients) != (count, len(expected))
                or not np.all(np.asarray(coefficients) == expected)):
            raise ValueError("The external checkpoint requires its fixed benchmark equation")
        indices, values = _sensors(coords, measurements, count, self.size, self.channel, self.device)
        seeds = [_seed(row, self.family, self.channel) for row in rows]
        with _checkout(self.root):
            fields = self.sampler.run(indices, values, seeds, warmup).detach()
        if fields.shape != (count, 2, self.size, self.size):
            raise ValueError("The external sampler returned an unexpected field shape")
        a, u = fields.transpose(2, 3).unbind(1)
        return {"final": (u.contiguous(), (-a).contiguous())}


class _Observation:
    """Single-channel sparse observation interface for the FunDPS solver."""

    type = "sparse"
    n_channels = 1

    def __init__(self, indices, values, channel, normalizer, loss):
        self.channel, self.indices = channel, indices
        self.normalizer, self.loss = normalizer, loss
        raw = values.new_zeros(len(values), 2, 1, values.shape[1])
        raw[:, channel, 0] = values
        self.measured = normalizer.normalize(raw)[:, channel, 0]

    def get_observation_loss(self, x_pred):
        channel = self.normalizer.normalize(x_pred)[:, self.channel]
        error = channel.flatten(1).gather(1, self.indices) - self.measured
        return self.loss(error[:, None, None, :], self.indices.shape[1])


class _FunDPS:
    # Observation loss, observation weight, physics weight, sigma_min and sigma_max.
    settings = {
        ("poisson", "forward"): ("mse", 1e4, 0., .002, 80.),
        ("poisson", "inverse"): ("mse", 2e4, 0., .01, 10.),
        ("helmholtz", "forward"): ("mse", 1e4, 1., .002, 80.),
        ("helmholtz", "inverse"): ("l2", 5e3, 1., .002, 80.),
    }

    def __init__(self, args, root, size, device, channel):
        path = Path(args.checkpoint) if args.checkpoint else root / "fun_pretrained" / (args.family + ".pkl")
        if not path.is_file():
            raise FileNotFoundError("Set --checkpoint to a trusted FunDPS checkpoint")
        from generation import dps
        from generation.loss import get_loss_func
        from generation.observation import PDEObservation
        from training.dataset_utils import DatasetNormalizer
        from training.noise_samplers import RBFKernel
        from utils.dataset_prop import STATS
        from neuralop.layers.spectral_convolution import SpectralConv

        if Path(dps.__file__).resolve() != root / "generation" / "dps.py":
            raise ImportError("FunDPS resolved outside the requested checkout")
        loss, obs, pde, low, high = self.settings[args.family, args.task]
        self.channel, self.dps = channel, dps
        self.recipe = dict(iterations=500, observation_loss=loss, observation_weight=obs,
                           pde_weight=pde, sigma_min=low, sigma_max=high, rho=7., rbf_scale=.05,
                           checkpoint_sha256=_sha256(path), sampler_sha256=_sha256(Path(dps.__file__)))
        self.solver = dps.PDESolverDPS(dict(dataset=args.family, batch_size=1, resolution=size,
            iterations=500, sigma_min=low, sigma_max=high, rho=7, observation=[],
            guidance={"weights": [obs, pde]}, outdir="", n_plots=0, n_process_steps=0))
        self.solver.device = device
        self.solver.save_indices = None
        self.solver.net = _ema(path, device)
        for layer in self.solver.net.modules():
            if isinstance(layer, SpectralConv) and not hasattr(layer, "enforce_hermitian_symmetry"):
                layer.enforce_hermitian_symmetry = True
        self.solver.normalizer = DatasetNormalizer(args.family, STATS[args.family])
        self.kernel = RBFKernel(2, size, size, scale=.05, device=device)
        self.loss = get_loss_func(loss)
        self.physics = PDEObservation(dict(type="pde", loss_type="huber", derivative_method="finite_diff"),
                                      args.family)

    def run(self, indices, values, seeds, warmup):
        solver = self.solver
        solver.batch_size = len(seeds)
        solver.num_steps = 4 if warmup else self.recipe["iterations"]
        sparse = _Observation(indices, values, self.channel, solver.normalizer, self.loss)

        def draw():
            # The external RBF kernel samples independent CPU normals before its GPU transform.
            with torch.random.fork_rng(devices=[]):
                draws = []
                for seed in seeds:
                    torch.default_generator.manual_seed(seed)
                    draws.append(self.kernel.sample(1))
                return torch.cat(draws, dim=0)

        progress = self.dps.tqdm
        self.dps.tqdm = lambda iterable, **kwargs: iterable
        solver.generate_latents = draw
        try:
            result, _ = solver.generate_single_batch([sparse, self.physics])
        finally:
            del solver.generate_latents
            self.dps.tqdm = progress
        return result


class _DiffusionPDE:
    """Batched Heun integration with the DiffusionPDE Poisson EMA and guidance weights."""

    def __init__(self, args, root, size, device, channel):
        config_path = root / "configs" / f"poisson-{args.task}.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        path = Path(args.checkpoint) if args.checkpoint else root / config["test"]["pre-trained"]
        self.net = _ema(path, device)
        if self.net.img_resolution != size or self.net.label_dim != 0:
            raise ValueError("Expected an unconditional Poisson EMA matching the external sensor grid")
        g = config["generate"]
        weights = [float(g["zeta_obs_a"]), float(g["zeta_obs_u"])]
        obs, pde = weights[channel], float(g["zeta_pde"])
        steps = int(config["test"]["iterations"])
        if steps != 2000 or min(obs, pde) <= 0 or weights[1-channel] != 0:
            raise ValueError("Expected the single-observed-channel 2,000-step Poisson recipe")
        rho = float(g["rho"])
        high = min(float(g["sigma_max"]), self.net.sigma_max) ** (1 / rho)
        low = max(float(g["sigma_min"]), self.net.sigma_min) ** (1 / rho)
        index = torch.arange(steps, dtype=torch.float64, device=device) / (steps - 1)
        levels = self.net.round_sigma((high + index * (low - high)) ** rho)
        self.levels = torch.cat((levels, levels.new_zeros(1)))
        self.device, self.size, self.channel = device, size, channel
        self.recipe = dict(iterations=steps, observation_weight=obs, pde_weight=pde,
                           checkpoint_sha256=_sha256(path), config_sha256=_sha256(config_path))

    def _step(self, state, i, indices, values):
        sigma, next_sigma = self.levels[i:i+2]
        x = state.detach().requires_grad_(True)
        denoised = self.net(x, self.net.round_sigma(sigma), class_labels=None).double()
        slope = (x - denoised) / self.net.round_sigma(sigma)
        proposal = x + (next_sigma - sigma) * slope
        if i + 1 < self.recipe["iterations"]:
            denoised = self.net(proposal, next_sigma, class_labels=None).double()
            corrected = (proposal - denoised) / next_sigma
            proposal = x + (next_sigma - sigma) * .5 * (slope + corrected)
        a = denoised[:, 0] * 2.15
        u = denoised[:, 1] / 36.5
        observed = a if self.channel == 0 else u
        error = observed.flatten(1).gather(1, indices) - values
        loss = self.recipe["observation_weight"] * torch.linalg.vector_norm(error, dim=1)
        if i > .8 * self.recipe["iterations"]:
            h = 1 / (self.size - 1)
            laplacian = (u[:, :-2, 1:-1] + u[:, 2:, 1:-1] + u[:, 1:-1, :-2]
                         + u[:, 1:-1, 2:] - 4 * u[:, 1:-1, 1:-1]) / h**2
            residual = laplacian - a[:, 1:-1, 1:-1]
            loss = .1 * loss + self.recipe["pde_weight"] * torch.linalg.vector_norm(
                residual.flatten(1), dim=1) / (self.size - 1)**2
        # The gradient of a sum leaves per-example guidance invariant to batch size.
        gradient, = torch.autograd.grad(loss.sum(), x)
        return proposal.detach() - gradient

    def run(self, indices, values, seeds, warmup):
        samples = []
        for seed in seeds:
            rng = torch.Generator(device=self.device).manual_seed(seed)
            samples.append(torch.randn((2, self.size, self.size), generator=rng, device=self.device))
        noise = torch.stack(samples).double()
        steps = self.recipe["iterations"]
        if warmup:
            # Exercise both the data-only and PDE-guided paths.
            for i in (0, int(.9 * steps)):
                state = self._step(noise * self.levels[i], i, indices, values)
        else:
            state = noise * self.levels[0]
            for i in range(steps):
                state = self._step(state, i, indices, values)
        return torch.stack((state[:, 0] * 2.15, state[:, 1] / 36.5), dim=1)
