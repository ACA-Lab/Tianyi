#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/lcm-sdxl
exec "$root/scripts/run_muxic500.sh" --bash -c '
    export MCDNN_USE_DETERMINISTIC_ALGO=1
    export OPENBLAS_NUM_THREADS=1
    exec /usr/bin/python3 -B -m tianyi.platforms.MUXI_C500.pokemon_trainer_sprite_pixelart.infer "$@"
' pokemon_trainer_sprite_pixelart "$@"
