#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/hunyuan3d-omni:/opt/tianyi/hunyuan3d-omni/deps:/opt/tianyi/hunyuan3d2/geometry:/opt/tianyi/hunyuan3d2/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.hunyuan3d_omni.infer "$@"
