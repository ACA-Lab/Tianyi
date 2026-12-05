#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --terdit -m torch.distributed.run --standalone --nproc-per-node=1 -m tianyi.platforms.MLU_590.terdit_600m.infer "$@"
