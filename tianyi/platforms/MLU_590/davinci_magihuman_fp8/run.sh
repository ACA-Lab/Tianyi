#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --magihuman-fp8 \
    -m torch.distributed.run --master-addr=127.0.0.1 --nproc-per-node=1 \
    --module tianyi.platforms.MLU_590.davinci_magihuman_fp8.infer "$@"
