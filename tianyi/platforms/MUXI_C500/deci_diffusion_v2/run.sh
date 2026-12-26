#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/deci-v2:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/transformers-4.51
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.deci_diffusion_v2.infer "$@"
