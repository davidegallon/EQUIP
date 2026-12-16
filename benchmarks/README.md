# Reconstruction benchmarks

Run the commands from the repository root. Accuracy comparisons give EQUIP and PINN the same equation and 500 sensor locations and readings. Forward reconstruction observes $f$ and scores $u$. Inverse reconstruction observes $u$ and scores $f$. Both directions use **256 × 256** for native data and **128 × 128** for the external DiffusionPDE benchmarks. The solver receives only the sparse measurements and the operator.

## Autoencoder validation

To compute the nine columns in Table 6, run the frozen autoencoder on the validation split. The command accepts either an exported folder or a selected autoencoder checkpoint.

```bash
python -m benchmarks.autoencoder --data data/stationary.h5 --checkpoint pretrained
python -m benchmarks.autoencoder --data data/stationary.h5 --checkpoint runs/autoencoder/best.pt --fd-cache runs/autoencoder/fd_energy.npz
```

By default the command uses the complete validation split. Add `--monitor` for the deterministic subset used during training, up to 30 cases per family. A training checkpoint supplies its own validation settings. Exported bundles use the default configuration. Pass `--config` to override those settings. Training prints the same columns during validation. Checkpoint selection uses operator error subject to the field error limits in the training configuration.

| Columns | Measurement |
|---|---|
| $u$, $f$ | Relative $L^2$ error at 512 fixed off-grid points per case |
| AD $u_x$, AD $u_y$ | Relative $L^2$ error of decoder coordinate derivatives at 256 of those points |
| AD operator | Relative $L^2$ error of the operator applied to the decoded solution, using the reference forcing at those same points |
| FD $u_x$, FD $u_y$, FD $u_{xx}$, FD $u_{yy}$ | Normalized root mean square error of centered differences along one fixed row and one fixed column of the solution grid |

For each FD column, the numerator is the mean squared error of the three-point centered stencil on the sampled line. Divide by the corresponding mean squared reference derivative over the full grid interior and take the square root. The denominator has a floor of $10^{-4}$ times the family mean derivative energy on the training split, with an absolute minimum of $10^{-30}$. The first run computes reference energies and caches them. Subsequent runs can reuse that cache. The test split is excluded.

The command writes a percentage table in Markdown and mean per-case ratios in JSON under `results/autoencoder/`. Each report includes the checkpoint checksum, archive identifiers and validation subset.

## Native test set

```bash
python -m benchmarks.native --data data/stationary.h5 --family poisson --task forward --method equip --cases 500 --batch-size 32
python -m benchmarks.native --data data/stationary.h5 --family poisson --task forward --method pinn --cases 500 --batch-size 32
```

Choose `poisson`, `helmholtz`, `advection_diffusion`, `cubic_reaction`, `quadratic_cubic_reaction` or `nonlinear_advection`. Use `--task inverse` for source recovery. Both methods select the same seeded permutation of test rows within the family. Each row has its own mask of distinct interior grid nodes. Record selection, masks, initialization and noise are independent of batch size.

## External DiffusionPDE test data

Point `--data` at the corresponding test MAT file or a directory containing `poisson.mat` and `helmholtz.mat`. The loader accepts MATLAB v5 and v7.3 files with at least 1,000 records. It reads `phi_data` for Poisson, `psi_data` for Helmholtz and `f_data` for both.

```bash
python -m benchmarks.diffusionpde --data data/test/helmholtz.mat --family helmholtz --task inverse --method equip --cases 500
python -m benchmarks.diffusionpde --data data/test/helmholtz.mat --family helmholtz --task inverse --method pinn --cases 500
```

The loader converts the file layout to $(x,y)$ order and the source sign to EQUIP's operator convention. Both equations have unit diffusion. Helmholtz uses $k=1$. Cases come from a seed-zero permutation of the first 1,000 records. The first 32 and next 68 are sorted separately. External masks use field-dependent random seeds. For forward Helmholtz, a separate deterministic draw replaces boundary locations with unused interior positions. EQUIP uses a constant guidance PDE weight of 0.003 for external forward reconstructions.

Both solvers return 128 × 128 fields on the original sensor grid. References and predictions are scored at the same nodes without interpolation.

## Accuracy

EQUIP reports both the guided and refined target error. The PINN uses one independent four-hidden-layer tanh network per case and optimizes both physical fields with Adam. Its observation loss and PDE loss are raw mean squared errors. Each update draws 2,048 new collocation locations per network. The accuracy run uses 30,000 updates by default. See the [PINN configuration](../configs/pinn.yaml).

The relative error is 100 times the Euclidean norm of the target error divided by the reference norm for each case. Helmholtz uses the strict grid interior. All other families use the full grid. Each run saves aggregate statistics and a cohort fingerprint under `results/`. Compare matching cohort, task and grid entries.

```bash
python -m benchmarks.summarize results
```

For an installation check, add `--quick-check` to an accuracy command. This processes one case at a reduced budget and skips report generation.

## CUDA timing

The timing benchmark uses the **external DiffusionPDE records**. The default comparison is inverse Poisson. Run one method at a time on the same dedicated GPU. Install the optional NVML bindings in the environment used for timing.

```bash
python -m pip install -e ".[timing]"
DATASET=data/test bash scripts/benchmark.sh timing
```

This runs EQUIP and collects both PINN endpoints in one optimization per case. The following commands run individual methods. FunDPS and DiffusionPDE require separate local checkouts, their dependencies and their released checkpoints. Only enable `--trust-external-code` for code and pickle files you trust. Run each adapter in the environment required by its solver.

```bash
python -m benchmarks.timing --data data/test --family poisson --task inverse --method equip
python -m benchmarks.timing --data data/test --family poisson --task inverse --method pinn --match-equip
python -m benchmarks.timing --data data/test --family poisson --task inverse --method fundps --external-root /path/to/FunDPS --trust-external-code --batch-sizes 1 2 5 10 20
python -m benchmarks.timing --data data/test --family poisson --task inverse --method diffusionpde --external-root /path/to/DiffusionPDE --trust-external-code --batch-sizes 1 2 5 10
```

FunDPS uses `fun_pretrained/<family>.pkl` with its 500-step sampler. The DiffusionPDE adapter uses `configs/poisson-<task>.yaml` and the specified Poisson checkpoint for 2,000 steps. Supply `--checkpoint` to override either weight path. Both adapters return fields directly on the external 128 × 128 sensor grid. These adapters are for timing only.

To run all four sequentially on inverse Poisson, set the paths to both trusted checkouts. Set `FUNDPS_PYTHON` and `DIFFUSIONPDE_PYTHON` to their Python executables if they use separate environments.

```bash
export FUNDPS_ROOT=/path/to/FunDPS
export DIFFUSIONPDE_ROOT=/path/to/DiffusionPDE
DATASET=data/test bash scripts/benchmark.sh timing-all --trust-external-code --batch-sizes 1 2 5
```

**Workload.** The default sizes are 1, 2, 5, 10, 20, 50 and 100. Sizes up to 10 use the same first ten records. Size 10 repeats the pass twice. Larger batches use the first 100 records. Set `--cases 100` to use the same 100 records at every batch size. Each batch size must divide the case count. Each size runs in its own process with a short warm-up.

**Time.** Each measurement synchronizes CUDA before starting and after transferring both final fields to the CPU. Per-case PINN initialization is included. Loading data and weights, warm-up, validation, and writing reports are excluded. Reported batch latency is the median of synchronized durations. Throughput divides the total number of completed reconstructions by their total duration.

**Memory.** New runs request 25 GiB (26,843,545,600 bytes) by default, capped at physical GPU capacity. Set `--memory-limit-bytes 25000000000` for a 25 GB decimal budget. The report stores both requested and effective byte limits. NVML samples whole-device usage every 10 ms including warm-up. Shorter spikes can be missed. Other processes on the GPU also count toward the peak. PyTorch allocated and reserved peaks are reported separately. Runs exceeding the measured limit or running out of memory are ineligible and have no reported throughput.

## PINN at matched time and 30,000 updates

Both launchers, `timing` and `timing-all`, first measure EQUIP. For each batch size, the PINN worker checks the dataset, sensor fingerprint, GPU model and memory budget before using the corresponding EQUIP median batch time as its target.

1. The PINN estimates the cost of predicting the grid and transferring both fields to the CPU during warm-up.
2. At the first whole update where elapsed time plus that estimate reaches the target, the worker records a prediction and its actual elapsed time.
3. The same optimizer, parameters and collocation stream continue to 30,000 updates. The fixed-budget measurement excludes the intermediate grid evaluation and transfer. Each endpoint includes its own field delivery. Scoring takes place after optimization.

The timing JSON and summary report both errors, achieved times and the number of matched cases. If a batch finishes before its time target, its cases count only toward the fixed-budget result. Compare the matched and fixed columns on the same cases. Repeated timing passes count once toward accuracy. If EQUIP cannot run within the memory budget, the launcher records only the fixed PINN timing for that shape.

To collect both PINN endpoints from a saved EQUIP timing report, run the following command **instead of** the full timing launcher. Use the report for the intended batch size and memory limit.

```bash
python -m benchmarks.matched_pinn --data data/test --timing results/timing/diffusionpde/poisson/inverse/equip_10_128_b1_26843545600.json
python -m benchmarks.summarize results
```

With the standalone `benchmarks.timing` command, omit `--match-equip` for fixed-budget timing only. The native accuracy command also defaults to 30,000 PINN updates.
