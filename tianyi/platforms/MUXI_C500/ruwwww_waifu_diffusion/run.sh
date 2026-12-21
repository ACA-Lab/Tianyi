#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/waifu-jit:/opt/tianyi/imgedit-judge:/opt/tianyi/clean-fid
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.ruwwww_waifu_diffusion.infer "$@"
