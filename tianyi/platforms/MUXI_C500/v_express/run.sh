#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/v-express/deps:/opt/tianyi/sdxl-lora-legacy:/opt/tianyi/insightface:/opt/tianyi/imageio-ffmpeg-0.4.9
export TIANYI_MUXI_OMP_NUM_THREADS=8
export PYTORCH_ENABLE_SAME_RAND_A100=1
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.v_express.infer "$@"
