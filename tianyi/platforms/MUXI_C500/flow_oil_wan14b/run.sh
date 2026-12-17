#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/workspace:/opt/tianyi/wan21:/opt/tianyi/vace-preview:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51
export TIANYI_MUXI_SHM_SIZE=16g
export PYTORCH_ENABLE_SAME_RAND_A100=1
exec "$root/scripts/run_muxic500.sh" --bash -c '
    export MCCL_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
    export MCCL_IB_DISABLE=1 NCCL_IB_DISABLE=1 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
    exec python3 -B -m torch.distributed.run --master-addr=127.0.0.1 --nproc-per-node=2 \
        --module tianyi.platforms.MUXI_C500.flow_oil_wan14b.infer "$@"
' flow_oil_wan14b "$@"
