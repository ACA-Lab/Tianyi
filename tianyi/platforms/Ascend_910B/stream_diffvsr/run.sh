#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/stream-diffvsr:/opt/sd1:/opt/sam:/opt/comfy-qwen:/opt/tianyi/wam
exec bash "$root/scripts/run_ascend910b.sh" --bash -c 'export TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=2
exec python -m tianyi.platforms.Ascend_910B.stream_diffvsr.infer "$@"' bash "$@"
