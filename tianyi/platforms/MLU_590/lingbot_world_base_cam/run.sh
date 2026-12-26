#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --lingbot-world -m torch.distributed.run \
    --standalone --nproc-per-node=8 --module tianyi.platforms.MLU_590.lingbot_world_base_cam.infer "$@"
