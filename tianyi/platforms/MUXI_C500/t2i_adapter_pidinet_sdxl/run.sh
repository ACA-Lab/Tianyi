#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/pidinet:/opt/tianyi/pillow-12.3:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/lcm-sdxl
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.t2i_adapter_pidinet_sdxl.infer "$@"
