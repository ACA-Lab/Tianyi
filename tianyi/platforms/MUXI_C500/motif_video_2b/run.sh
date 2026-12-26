#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/motif-video:/opt/tianyi/diffusers-0.40:/opt/tianyi/transformers-5.8:/opt/tianyi/peft-0.21
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.motif_video_2b.infer "$@"
