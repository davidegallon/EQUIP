# Stationary two-dimensional data

Run from the root of the repository. The production plan uses seed 20261215. The first command checks the sampling quotas without writing fields.

```bash
python -m data_generation.generate --plan-only
python -m data_generation.generate --workers 16 --audit-workers 4 --output data/stationary.h5
```

The regular 256 × 256 field grids alone require about 49 GiB for 100,000 rows. Allow additional space for the off-grid probes, solver metadata and training products. Workers solve independent cases. One process writes the HDF5 file. Repeating the command with the same configuration and generator resumes unfinished rows. A failed numerical check leaves the archive unfinished and identifies the row for investigation.

For a short installation check, use `python -m data_generation.generate --smoke`. This creates `data/smoke.h5` with 18 records, one per split and family. It uses coarser solves and skips the independent FEM audit. The trainers require the matching `--smoke` flag.

## Operator distribution

The equation on $(0,1)^2$ is

$$
-a_x u_{xx}-a_y u_{yy}+b_x u_x+b_y u_y+c u+d u^2+\beta u^3=f,\qquad u|_{\partial\Omega}=0.
$$

| Family | Rows | Isotropic rows | Operator |
|---|---:|---:|---|
| Poisson | 10,000 | 2,500 | Diffusion only |
| Helmholtz | 20,000 | 5,000 | Diffusion and $c=-k^2$ |
| Advection–diffusion | 20,000 | 5,000 | Linear drift and $c\in[0,2]$ |
| Cubic reaction | 20,000 | 5,000 | $cu+\beta u^3$ |
| Quadratic–cubic reaction | 20,000 | 5,000 | $cu+du^2+\beta u^3$ |
| Nonlinear advection | 10,000 | 2,500 | Linear drift with quadratic–cubic reaction |

The seeded sampler allocates 90% of each family to training, 5% to validation and 5% to testing. It draws an independent source for every row. The repeated unit Poisson and unit $k=1$ Helmholtz operators test new sources at fixed coefficients. The other operators have unique coefficient vectors. Isotropy quotas apply to each complete family.

Poisson and Helmholtz use unit isotropic diffusion or independent coefficients uniform on $[0.5,1.5]$. The Helmholtz sampler assigns 2,000 unit operators with $k=1$, 3,000 unit-diffusion operators with variable $k$ and 15,000 anisotropic operators. Variable wavenumbers are proposed uniformly on $[1,7]$. The acceptance condition uses only the proposed coefficients

$$
g=\min_{m,n\ge1}|\pi^2(a_x m^2+a_y n^2)-k^2|\ge1.5k.
$$

A rejected proposal is redrawn within its assigned class. The class totals therefore hold after screening.

The advection families draw diffusion log-uniformly on $[0.02,0.05]$ and speed uniformly on $[0.25,1]$ with a uniform direction. Each directional boundary layer must span at least six grid intervals. Pure reaction families use log-uniform diffusion on $[0.001,0.05]$. For nonlinear reactions the cubic coefficient lies in $[1,30]$. The sampler screens the quadratic term using $\pi^2(a_x+a_y)+c-d^2/(3\beta)>0$. The exact distributions and probabilities are in [the configuration](../configs/dataset.yaml) and [the sampler](coefficients.py).

## Forcing and numerical references

Each forcing uses a separable cosine expansion with 128 modes per axis. The constant mode is zero. For independent standard Gaussian draws $\xi_{mn}$, the remaining coefficients are

$$
C_{mn}=\frac{-3\xi_{mn}}{\pi^2(m^2+n^2)+9}.
$$

The cosine basis uses the coordinate map $T(x)=(127x+0.5)/128$, with the same map for $y$. The PDE solve uses this continuous forcing at its sampled amplitude. For Helmholtz, only the exact stored edge pixels of $f$ are zeroed.

Poisson and Helmholtz use a Dirichlet sine expansion, with an analytic projection of the cosine source. The other families use centered finite differences and a damped Newton solve for nonlinear terms. The generator compares changes between resolutions and interpolation onto the stored mesh. It preselects 20 independent checks per family and flags additional rows when field or gradient differences exceed the configured tolerances.

Independent checks use biquadratic finite elements, streamline stabilization for advective terms, mesh refinement and a higher quadrature order. The tolerances are 0.1% for the field and 1% for its gradient. These are numerical convergence diagnostics.

## HDF5 layout

| Dataset | Shape | Meaning |
|---|---|---|
| `fields` | [N, 2, 256, 256] | Physical solution and forcing, x before y |
| `grid_axis` | [256] | Both endpoints included |
| `coefficients` | [N, 7] | `[ax, ay, bx, by, c, d, beta]` |
| `family_id`, `operator_id`, `source_id`, `source_seed` | [N] | Row identities and source reproducibility |
| `split` | [N] | 0 training, 1 validation, 2 test |
| `query_coords`, `query_values`, `query_gradients` | [N, 1024, 2] | Uniform interior points, $(u,f)$ and $(u_x,u_y)$ |
| `audit_coords`, `audit_values`, `audit_gradients` | [N, 512, 2] | Boundary-strip probes |
| `scales`, `gradient_scales` | [6, 2] | Training-only RMS statistics by family |

An archive is available to training once all required checks have completed and the writer sets the `finalized` attribute.
