#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_PYTHONPATH=/opt/krea:/opt/krea/deps:/opt/tianyi/transformers-4.51:/opt/tianyi/diffusers-0.36:/opt/tianyi/humo/deps:/opt/tianyi/liveportrait/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.krea_realtime_video_fp8.infer "$@"
