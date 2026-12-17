#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/lingbot-world:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/vace-preview:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51
export TIANYI_MUXI_SHM_SIZE=16g
export PYTORCH_ENABLE_SAME_RAND_A100=1
exec "$root/scripts/run_muxic500.sh" --bash -c '
    export MCCL_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
    export MCCL_IB_DISABLE=1 NCCL_IB_DISABLE=1
    exec python3 -B -m torch.distributed.run \
        --master-addr=127.0.0.1 --nproc-per-node=2 \
        --module tianyi.platforms.MUXI_C500.lingbot_world_base_cam.infer "$@"
' lingbot_world_base_cam "$@"
