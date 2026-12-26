#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/neon-edm/deps
exec "$root/scripts/run_muxic500.sh" --bash -c '
    export TIANYI_NEON_SOURCE=/opt/tianyi/neon-edm/edm
    export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
    exec python3 -m tianyi.platforms.MUXI_C500.neon_edm_ffhq.infer "$@"
' neon-edm "$@"
