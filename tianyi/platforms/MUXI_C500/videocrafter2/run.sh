#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
model=/opt/tianyi/videocrafter2
export TIANYI_MUXI_PYTHONPATH="/opt/tianyi/av-17.1:$model:$model/scripts/evaluation:$model/deps"
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.videocrafter2.infer "$@"
