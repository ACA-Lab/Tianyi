#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/sdxl-lora-legacy
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.chenkinnoob_xl_v0_5.infer "$@"
