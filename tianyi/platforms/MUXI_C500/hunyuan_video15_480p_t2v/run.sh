#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/hunyuan-video15:/opt/tianyi/hunyuan-video15/deps:/opt/tianyi/transformers-4.57:/opt/tianyi/cinescale/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.hunyuan_video15_480p_t2v.infer "$@"
