#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/sd1:/opt/wan:/opt/flux:/opt/pixart
exec bash "$root/scripts/run_ascend910b.sh" --bash -c 'export TORCH_COMPILE_DISABLE=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
exec python -m tianyi.models.skyreels_v2_i2v_1_3b_540p_native.infer "$@"' bash "$@"
