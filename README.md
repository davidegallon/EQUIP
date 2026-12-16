# EQUIP

EQUIP reconstructs a stationary two-dimensional solution and its forcing from sparse point measurements. It combines a joint field autoencoder, an equation-conditioned latent diffusion transformer and a differentiable PDE residual.

| Task | Measured at sensors | Target field |
|---|---|---|
| Forward | Forcing $f$ | Solution $u$ |
| Inverse | Solution $u$ | Forcing $f$ |

The input also specifies the equation and its physical coefficients. The native domain is the unit square with homogeneous Dirichlet conditions on $u$.

## Quick start

From the repository root, use a Python 3.10+ environment with a PyTorch installation appropriate for your device.

```bash
python -m pip install -e .
python -m examples.forward --quick-check
python -m examples.inverse --quick-check
```

The two short checks load the supplied networks, reconstruct from 500 point measurements, and check that both output fields are finite. They use two noise levels and one refinement update. For full reconstructions and error plots, run

```bash
python -m examples.forward
python -m examples.inverse
```

The examples select CUDA when available. Full-budget reconstruction is computationally intensive on CPU. The output figures are written to `results/examples/`. The examples contain independently generated Poisson and Helmholtz fields. Only the sensor data, operator and family enter reconstruction.

## Reconstruct your own fields

In this Poisson example, each row of `sample["xy"]` gives the spatial coordinates $(x,y)$ of one sensor. The corresponding entry in `sample["values"]` gives the measured forcing $f(x,y)$. For an inverse problem, set `task="inverse"` and supply measurements of $u$ at the sensor locations.

```python
import numpy as np
from equip import EQUIP

solver = EQUIP.from_pretrained("pretrained")
with np.load("examples/poisson.npz") as sample:
    result = solver.reconstruct(
        task="forward",
        family="poisson",
        coefficients=sample["coefficients"],
        coordinates=sample["xy"],
        measurements=sample["values"],
        resolution=256,
        seeds=[2026],
    )

u, f = result.u, result.f
u_initial = result.u_after_diffusion
f_initial = result.f_after_diffusion
```

The example uses 500 measurements to reconstruct $u$ and $f$ on a 256 × 256 grid. Use `result.u` and `result.f` for the refined fields, or `result.u_after_diffusion` and `result.f_after_diffusion` to inspect them before refinement. The model handles normalization internally using fixed scales for each family.

The seven input coefficients are ordered as `[ax, ay, bx, by, c, d, beta]` for

$$
-a_x u_{xx} - a_y u_{yy} + b_x u_x + b_y u_y + c u + d u^2 + \beta u^3 = f.
$$

Each HDF5 row stores the same seven values in that order. For example, Poisson with unit diffusion uses `[1, 1, 0, 0, 0, 0, 0]` and Helmholtz with unit diffusion uses `[1, 1, 0, 0, -k**2, 0, 0]`.

## Reconstruction

1. The autoencoder maps a 256 × 256 field pair to a 16 × 16 grid of 32-dimensional latent tokens. The field encoder uses a shared embedding across equations.
2. A prefix tokenizer encodes signs, differential operators, numerical coefficients and powers. A learned equation encoder conditions the latent denoiser.
3. Starting from one Gaussian draw, each noise level uses four Adam updates on the noisy latent followed by one Euler step. Gradients propagate through the denoiser and the continuous decoder. Spatial derivatives use coordinate autograd.
4. A fresh Adam optimizer refines the generated latent. Both fields vary through the latent while the decoder parameters stay fixed.

The observation loss divides the measured-point MSE by the observed mean square plus a numerical floor. The physical residual loss divides its mean square by a detached copy plus a floor. Each case is normalized separately. PDE chunks accumulate gradients across the full point set.

| Parameter | Forward | Inverse |
|---|---:|---:|
| Euler steps | 256 | 256 |
| Guidance learning rate | 0.015 | 0.05 |
| Guidance PDE weight | 0.005 or 0.010 | 0.0005 |
| Guidance points / chunk | 256 / 256 | 256 / 256 |
| Latent updates | 200 | 500 |
| Refinement learning rate | 0.01 | 0.025 |
| Refinement PDE weight | 0.0001 | 0.00001 |
| Refinement points / chunk | 512 / 256 | 512 / 256 |

Forward cubic and quadratic–cubic reaction use 0.010. The external DiffusionPDE forward benchmark uses 0.003. See [forward](configs/forward.yaml) and [inverse](configs/inverse.yaml) settings.

## Pretrained parameters

The `pretrained/` folder contains the autoencoder, the exponential moving average (EMA) weights of the denoiser and the normalization statistics used for inference. The [manifest](pretrained/manifest.json) lists the model settings and file checksums.

## Generate and train

The [dataset configuration](configs/dataset.yaml) specifies 100,000 samples split into 90,000 for training, 5,000 for validation and 5,000 for testing.

| PDE family | Share of dataset |
|---|---:|
| Poisson | 10% |
| Helmholtz | 20% |
| Advection–diffusion | 20% |
| Cubic reaction | 20% |
| Quadratic–cubic reaction | 20% |
| Nonlinear advection | 10% |

Preview the sampling plan without solving any equations, then generate the HDF5 archive and train the networks. These commands use four local GPU processes for each training stage. Set `GPUS=1` for one process.

```bash
python -m data_generation.generate --plan-only
WORKERS=16 AUDIT_WORKERS=4 bash scripts/generate_data.sh
GPUS=4 bash scripts/train_autoencoder.sh
GPUS=4 bash scripts/train_diffusion.sh
python -m equip.training.export --output runs/trained_bundle
```

The diffusion script first encodes training and validation rows with the selected autoencoder. It estimates the coordinate-wise mean and standard deviation on training rows. The trainers write validation-selected weights and a separate resumable checkpoint. To resume, repeat the corresponding training command with `--resume`. Use the same configuration, dataset and process count. The export command checks that the denoiser references the specified autoencoder and writes a new inference folder.

The following CPU-compatible check exercises generation, training and encoding at reduced cost. It keeps temporary artifacts separate from full training.

```bash
python -m data_generation.generate --smoke
python -m equip.training.train_autoencoder --smoke --data data/smoke.h5 --output runs/check/ae
python -m equip.training.encode_latents --smoke --data data/smoke.h5 --checkpoint runs/check/ae/best.pt --output runs/check/latents.h5 --batch-size 1
python -m equip.training.train_diffusion --smoke --data runs/check/latents.h5 --output runs/check/edm
```

## Validation and benchmarks

Run the autoencoder on the full validation split to print the field, coordinate derivative, operator and finite-difference errors for Table 6. The command saves an aggregate Markdown table and JSON report. Provide a selected checkpoint or an exported bundle.

```bash
python -m benchmarks.autoencoder --data data/stationary.h5 --checkpoint runs/autoencoder/best.pt
```

The sparse reconstruction benchmarks use the original grid for each dataset.

| Dataset | Forward | Inverse |
|---|---:|---:|
| Six native PDE families | 256 × 256 | 256 × 256 |
| External DiffusionPDE benchmarks | 128 × 128 | 128 × 128 |

Run the native accuracy benchmarks in both directions with the following commands.

```bash
bash scripts/evaluate.sh --cases 500 --batch-size 32
bash scripts/benchmark.sh pinn --cases 500 --batch-size 32
python -m benchmarks.summarize results
```

The [benchmark guide](benchmarks/README.md) covers external records, CUDA timing and device memory. The timing launcher runs inverse Poisson on DiffusionPDE data by default. It records the PINN prediction at EQUIP's median batch time and continues the same fit to 30,000 updates.

```bash
python -m pip install -e ".[timing]"
DATASET=data/test bash scripts/benchmark.sh timing --batch-sizes 1
```

Accuracy reports give the mean per-case relative L2 error in the recovered field. Helmholtz uses the strict interior. Check the dataset, observation fingerprint, scoring grid and task when comparing runs.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover field and latent geometry, physical derivatives, symbolic equation consistency, frozen networks and the sparse inference interface. [requirements.txt](requirements.txt) lists the versions used for the CPU checks.
