#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/joyvasa:/opt/tianyi/joyvasa/src/utils/dependencies/XPose:/opt/tianyi/humo/deps:/opt/tianyi/one-to-all/deps:/opt/tianyi/liveportrait/deps:/opt/tianyi/magihuman-fp8/deps
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.joyvasa.infer "$@"
