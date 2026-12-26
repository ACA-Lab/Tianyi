#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../../.." && pwd)
# Diffusers 0.36 preserves the checkpoint behavior used for precision validation.
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/transformers-4.51:/opt/tianyi/diffusers-0.36
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.qwen_image_edit_2511_fp8.infer "$@"
