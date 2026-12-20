#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100 DISABLE_PYTORCH_USE_FLASHATTN
export TIANYI_MUXI_SHM_SIZE=16g
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/peft-0.19:/opt/tianyi/diffusers-0.38:/opt/tianyi/transformers-4.51:/opt/tianyi/httpx-0.28:/opt/tianyi/imageio-2.38:/opt/tianyi/bernini/renderer-deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.ltx_video_097_distilled.infer "$@"
