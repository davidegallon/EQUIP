#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cache=${LATENTS:-runs/latents.h5}
python -u -m equip.training.encode_latents --data "${DATASET:-data/stationary.h5}" \
    --checkpoint "${AUTOENCODER:-runs/autoencoder/best.pt}" --output "$cache"
if [[ "${GPUS:-1}" == 1 ]]; then
    exec python -u -m equip.training.train_diffusion --data "$cache" "$@"
fi
exec python -m torch.distributed.run --standalone --nproc-per-node="$GPUS" -m equip.training.train_diffusion \
    --data "$cache" "$@"
