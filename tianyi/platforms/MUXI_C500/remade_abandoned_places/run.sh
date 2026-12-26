#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/wan21:/opt/tianyi/vace-preview:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51
export PYTORCH_ENABLE_SAME_RAND_A100=1
exec "$root/scripts/run_muxic500.sh" -m torch.distributed.run \
    --master-addr=127.0.0.1 --nproc-per-node=1 --module tianyi.platforms.MUXI_C500.remade_abandoned_places.infer "$@"
