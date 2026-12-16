#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
IFS=, read -r -a renders <<< "${MUXI_RENDER_DEVICES:-}"
if [ "${#renders[@]}" -ne 2 ]; then
    echo "Set MUXI_RENDER_DEVICES to two allocated render nodes." >&2
    exit 1
fi
unset PYTORCH_ENABLE_SAME_RAND_A100
runtime=/opt/tianyi
export TIANYI_MUXI_PYTHONPATH="$runtime/wan22-a14b:$runtime/qwen-edit-sdpa:$runtime/pyramid-sd3:$runtime/diffusers-0.36:$runtime/accelerate-1.13:$runtime/transformers-4.51:$runtime/vace-preview"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wan22_t2v_a14b_native.infer "$@"
