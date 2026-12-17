#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_FA_VERSION=auto
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/hidream-o1/fp8:/opt/tianyi/diffusers-0.37:/opt/tianyi/transformers-4.57:/opt/tianyi/accelerate-1.15:/opt/tianyi/wam
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.hidream_o1_dev_fp8.infer "$@"
