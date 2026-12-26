#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=4
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/seedvr2:/opt/tianyi/diffusers-0.35:/opt/tianyi/qwen-edit-sdpa
exec "$root/scripts/run_muxic500.sh" -m torch.distributed.run --master-addr=127.0.0.1 --nproc-per-node=1 \
    -m tianyi.platforms.MUXI_C500.seedvr2_7b.infer "$@"
