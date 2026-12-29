#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/diffusion-as-shader:/opt/sd1:/opt/wan:/opt/kleinkv:/opt/comfy
exec bash "$root/scripts/run_ascend910b.sh" --bash -c 'export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
exec python -m tianyi.platforms.Ascend_910B.diffusion_as_shader.infer "$@"' bash "$@"
