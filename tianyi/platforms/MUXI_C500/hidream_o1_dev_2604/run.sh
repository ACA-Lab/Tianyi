#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_FA_VERSION=2
runtime=/opt/tianyi
export TIANYI_MUXI_PYTHONPATH="$runtime/hidream-o1/transformers-4.57.3:$runtime/bernini/transformers-4.57.3:$runtime/diffusers-0.36:$runtime/transformers-4.57:$runtime/accelerate-1.15:$runtime/wam"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.hidream_o1_dev_2604.infer "$@"
