#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/workspace:/opt/tianyi/sana-wm:/opt/tianyi/transformers-4.51:/opt/tianyi/imgedit-judge:/opt/tianyi/diffusers-0.37.1
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.sana_video_2b_480p_native.infer "$@"
