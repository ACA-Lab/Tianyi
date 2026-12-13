#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --lingbot-world-v2 -m torch.distributed.run \
    --standalone --nproc-per-node=5 --module tianyi.platforms.MLU_590.lingbot_world_v2_causal_fast.infer "$@"
