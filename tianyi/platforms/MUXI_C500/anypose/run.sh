#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export MUXI_RENDER_DEVICES="${MUXI_RENDER_DEVICE:?Set the first render node},${MUXI_SECOND_RENDER_DEVICE:?Set the second render node}"
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/peft-0.19:/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/httpx-0.28
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.anypose.infer "$@"
