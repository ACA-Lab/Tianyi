#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/mobilewan/scripts:/opt/tianyi/mobilewan:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/httpx-0.28:/opt/tianyi/ltx23:/opt/tianyi/pixart-caption
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.mobilewan.infer "$@"
