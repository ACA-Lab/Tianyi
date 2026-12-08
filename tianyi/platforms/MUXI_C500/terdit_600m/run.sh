#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/terdit:/opt/tianyi/terdit/fairscale:/opt/tianyi/terdit/deps:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.35
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" --bash -c \
    'export RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29500 TORCHDYNAMO_DISABLE=1
     exec python3 -B -m tianyi.platforms.MUXI_C500.terdit_600m.infer "$@"' python3 "$@"
