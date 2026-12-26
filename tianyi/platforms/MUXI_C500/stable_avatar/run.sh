#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/stable-avatar:/opt/tianyi/stable-avatar/deps:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/av-17.1
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.stable_avatar.infer "$@"
