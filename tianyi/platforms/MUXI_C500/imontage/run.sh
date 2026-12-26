#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/imontage:/opt/tianyi/diffusers-0.32:/opt/tianyi/transformers-4.51:/opt/tianyi/hunyuan-video:/opt/tianyi/vace-preview
exec "$root/scripts/run_muxic500.sh" -m torch.distributed.run --standalone \
    --nproc-per-node=1 --module tianyi.platforms.MUXI_C500.imontage.infer "$@"
