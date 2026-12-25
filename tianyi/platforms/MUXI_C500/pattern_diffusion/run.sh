#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=4
exec "$root/scripts/run_muxic500.sh" --bash -c '
    export MCDNN_USE_DETERMINISTIC_ALGO=1
    export ENABLE_BLAS_DETERMINISTIC_MODE=1
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    exec /usr/bin/python3 -B -m tianyi.platforms.MUXI_C500.pattern_diffusion.infer "$@"
' pattern_diffusion "$@"
