#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/pixeldit:/opt/tianyi/pixnerd/deps:/opt/tianyi/qwen-edit-sdpa
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" --bash -c \
    'TORCH_COMPILE_DISABLE=1 exec python3 -B -m tianyi.platforms.MUXI_C500.pixeldit_xl_imagenet256.infer "$@"' python3 "$@"
