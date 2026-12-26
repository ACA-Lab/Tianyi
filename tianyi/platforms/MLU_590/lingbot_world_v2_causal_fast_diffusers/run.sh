#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --lingbot-world-v2-diffusers -m torch.distributed.run \
    --master-addr=127.0.0.1 --nproc-per-node=4 --module tianyi.platforms.MLU_590.lingbot_world_v2_causal_fast_diffusers.infer "$@"
