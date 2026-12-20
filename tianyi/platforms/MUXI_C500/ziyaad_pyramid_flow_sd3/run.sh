#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_ASSET_DIR=${TIANYI_ASSET_DIR:-"$root/outputs"}
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/ltx23:/opt/tianyi/pillow-12.3:/opt/tianyi/pyramid-flow:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51
exec "$root/scripts/run_muxic500.sh" --bash -ec '
    export TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
    exec python3 -B -m tianyi.platforms.MUXI_C500.ziyaad_pyramid_flow_sd3.infer "$@"
' bash "$@"
