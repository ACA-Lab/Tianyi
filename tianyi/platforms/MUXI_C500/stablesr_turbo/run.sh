#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/stablesr-turbo/deps:/opt/tianyi/zero123
exec "$root/scripts/run_muxic500.sh" --bash -c '
    export MCDNN_USE_DETERMINISTIC_ALGO=1
    export ENABLE_BLAS_DETERMINISTIC_MODE=1
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    exec /usr/bin/python3 -B -m tianyi.platforms.MUXI_C500.stablesr_turbo.infer "$@"
' stablesr_turbo "$@"
