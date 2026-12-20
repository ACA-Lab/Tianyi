#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --lingbot-world-fast -m torch.distributed.run \
    --standalone --nproc-per-node=4 --module tianyi.platforms.MLU_590.lingbot_world_fast.infer "$@"
