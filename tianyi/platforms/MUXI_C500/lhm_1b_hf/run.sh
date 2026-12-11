#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/lhm/deps:/hf/tianyi/lhm/LHM/.tianyi-python:/hf/tianyi/lhm/LHM:/hf/tianyi/lhm/LHM/engine/pose_estimation
export TIANYI_MUXI_OMP_NUM_THREADS=1
exec "$root/scripts/run_muxic500.sh" --bash -c '
    export LHM_SOURCE=/hf/tianyi/lhm/LHM
    export LHM_GFPGAN_WEIGHTS=$LHM_SOURCE/gfpgan/weights
    export PYTHONHASHSEED=42 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    exec python3 -m tianyi.platforms.MUXI_C500.lhm_1b_hf.infer "$@"
' _ "$@"
