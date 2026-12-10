#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/alayaworld/deps:/opt/tianyi/diffusers-0.36:/opt/tianyi/da3/src:/opt/tianyi/da3:/opt/tianyi/seine/deps
export TIANYI_MUXI_SHM_SIZE=16g
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.alayaworld.infer "$@"
