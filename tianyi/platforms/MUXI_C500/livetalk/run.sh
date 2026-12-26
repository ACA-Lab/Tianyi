#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/livetalk:/opt/tianyi/livetalk/OmniAvatar:/opt/tianyi/livetalk/deps:/opt/tianyi/transformers-4.51:/opt/tianyi/clear-cogvideox:/opt/tianyi/humo/deps:/opt/tianyi/ltx23
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.livetalk.infer "$@"
