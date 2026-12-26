#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_SHM_SIZE=12g
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/linum-v2:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/seine/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.linum_v2_720p.infer "$@"
