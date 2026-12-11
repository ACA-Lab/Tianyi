#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/cubepart:/opt/tianyi/cubepart/deps
export TIANYI_MUXI_OMP_NUM_THREADS=8
exec "$root/scripts/run_muxic500.sh" --bash -c '
    export CUBEPART_INITIAL_NOISE=$1 TORCHDYNAMO_DISABLE=1 OPENBLAS_NUM_THREADS=8
    shift
    exec python3 -m tianyi.platforms.MUXI_C500.cubepart.infer "$@"
' _ "${TIANYI_CUBEPART_INITIAL_NOISE:-}" "$@"
