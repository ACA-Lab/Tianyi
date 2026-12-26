#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
: "${MUXI_SECOND_RENDER_DEVICE:?Set MUXI_SECOND_RENDER_DEVICE to the second allocated render node}"
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/skyreels-v1:/opt/tianyi/skyreels-v1/diffusers-source/src:/opt/tianyi/skyreels-v1/para
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.skyreels_v1_hunyuan_i2v.infer "$@"
