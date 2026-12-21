#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/transformers-4.57:/opt/tianyi/httpx-0.28:/opt/tianyi/ltx23
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.sana_video_2b_720p.infer "$@"
