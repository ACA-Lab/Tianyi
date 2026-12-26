#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt "a photo of a bench" --output /outputs/hotshot_sdxl_512/bench.png
fi
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/sv3d/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.hotshot_sdxl_512.infer "$@"
