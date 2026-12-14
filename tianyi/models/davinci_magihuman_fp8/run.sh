#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-magihuman-fp8     python -m torch.distributed.run --standalone --nproc-per-node=1     --module tianyi.models.davinci_magihuman_fp8.infer "$@"
