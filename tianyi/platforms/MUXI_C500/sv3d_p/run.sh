#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/sv3d:/opt/tianyi/sv3d/deps:/opt/tianyi/transformers-4.57:/opt/tianyi/hi3d/deps:/opt/tianyi/hunyuan-video15/deps
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.sv3d_p.infer "$@"
