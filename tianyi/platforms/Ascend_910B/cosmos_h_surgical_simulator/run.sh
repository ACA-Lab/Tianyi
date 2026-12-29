#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/cosmos-h-surgical/deps:/opt/sd1:/opt/sd15:/opt/vbench:/opt/comfy-qwen
exec bash "$root/scripts/run_ascend910b.sh" --bash -c 'export PATH="/opt/ffmpeg44/bin:$PATH" NO_ALBUMENTATIONS_UPDATE=1 TORCH_COMPILE_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
exec python -m tianyi.models.cosmos_h_surgical_simulator.infer "$@"' bash "$@"
