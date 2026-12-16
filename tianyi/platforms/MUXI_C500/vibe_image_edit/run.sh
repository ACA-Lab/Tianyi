#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/vibe
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.vibe_image_edit.infer "$@"
