#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export MUXI_RENDER_DEVICES="${MUXI_RENDER_DEVICES:?Select two C500 render nodes}"
export TIANYI_MUXI_SHM_SIZE=32g
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/moviigen:/opt/tianyi/diffusers-0.36
exec "$root/scripts/run_muxic500.sh" --bash -ec '
    export NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1 GLOO_SOCKET_IFNAME=lo OPENBLAS_NUM_THREADS=4
    exec python3 -B -m tianyi.platforms.MUXI_C500.moviigen_1_1.infer "$@"
' bash "$@"
