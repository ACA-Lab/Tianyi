#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/magihuman-fp8:/opt/tianyi/magihuman-fp8/deps:/opt/tianyi/ltx23
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m torch.distributed.run --standalone --nproc-per-node=1 \
  --module tianyi.platforms.MUXI_C500.davinci_magihuman_fp8.infer "$@"
