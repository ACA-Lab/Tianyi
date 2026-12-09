#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/mova:/opt/tianyi/mova/deps:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.57:/opt/tianyi/httpx-0.28:/opt/tianyi/ltx23
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m torch.distributed.run \
    --standalone --nproc-per-node=1 --module tianyi.platforms.MUXI_C500.mova_360p.infer "$@"
