#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/sd15-controlnet:/opt/tianyi/accelerate-1.13
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.t2i_adapter_lineart_sdxl.infer "$@"
