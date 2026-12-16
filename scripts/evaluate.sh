#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
dataset=${DATASET:-data/stationary.h5}
families=(poisson helmholtz advection_diffusion cubic_reaction quadratic_cubic_reaction nonlinear_advection)
module=benchmarks.native
if [[ "${BENCHMARK:-native}" == diffusionpde ]]; then
    module=benchmarks.diffusionpde
    families=(poisson helmholtz)
    dataset=${DATASET:-data/test}
elif [[ "${BENCHMARK:-native}" != native ]]; then
    echo "Choose native or diffusionpde" >&2
    exit 2
fi
for family in "${families[@]}"; do
    for task in forward inverse; do
        python -u -m "$module" --method equip --data "$dataset" --family "$family" --task "$task" "$@"
    done
done
