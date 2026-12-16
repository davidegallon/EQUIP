#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${GPUS:-1}" == 1 ]]; then
    exec python -u -m equip.training.train_autoencoder "$@"
fi
exec python -m torch.distributed.run --standalone --nproc-per-node="$GPUS" -m equip.training.train_autoencoder "$@"
