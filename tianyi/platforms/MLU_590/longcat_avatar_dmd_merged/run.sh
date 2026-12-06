#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --longcat-avatar -m torch.distributed.run \
    --standalone --nproc-per-node=4 --module tianyi.platforms.MLU_590.longcat_avatar_dmd_merged.infer "$@"
