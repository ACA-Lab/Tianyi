#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --seedvr2-native \
    -m torch.distributed.run --master-addr=127.0.0.1 --master-port=29500 --nproc-per-node=1 \
    -m tianyi.platforms.MLU_590.seedvr2_7b.infer "$@"
