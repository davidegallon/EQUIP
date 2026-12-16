#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
    pinn)
        shift
        dataset=${DATASET:-data/stationary.h5}
        for family in poisson helmholtz advection_diffusion cubic_reaction quadratic_cubic_reaction nonlinear_advection; do
            for task in forward inverse; do
                python -u -m benchmarks.native --method pinn --data "$dataset" --family "$family" --task "$task" "$@"
            done
        done
        ;;
    timing|timing-all)
        mode=$1
        shift
        common=(--data "${DATASET:-data/test}" --family "${FAMILY:-poisson}" --task "${TASK:-inverse}")
        if [[ "$mode" == timing-all ]]; then
            [[ "${FAMILY:-poisson}" == poisson ]] || { echo "All four samplers support Poisson." >&2; exit 2; }
            [[ "${1:-}" == --trust-external-code ]] || {
                echo "For trusted checkouts and pickle files use timing-all --trust-external-code" >&2
                exit 2
            }
            shift
            : "${FUNDPS_ROOT:?Specify the FunDPS checkout}"
            : "${DIFFUSIONPDE_ROOT:?Specify the DiffusionPDE checkout}"
        fi
        python -u -m benchmarks.timing "${common[@]}" --method equip "$@"
        python -u -m benchmarks.timing "${common[@]}" --method pinn --match-equip "$@"
        if [[ "$mode" == timing-all ]]; then
            "${FUNDPS_PYTHON:-python}" -u -m benchmarks.timing "${common[@]}" --method fundps \
                --external-root "$FUNDPS_ROOT" --trust-external-code "$@"
            "${DIFFUSIONPDE_PYTHON:-python}" -u -m benchmarks.timing "${common[@]}" --method diffusionpde \
                --external-root "$DIFFUSIONPDE_ROOT" --trust-external-code "$@"
        fi
        ;;
    *)
        echo "Usage: bash scripts/benchmark.sh {pinn|timing|timing-all} [options]" >&2
        exit 2
        ;;
esac
