#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-open-sora-plan-v13 python -m torch.distributed.run \
    --standalone --nproc_per_node=1 --module tianyi.models.open_sora_plan_v13.infer "$@"
