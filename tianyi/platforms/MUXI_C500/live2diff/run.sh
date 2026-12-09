#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/live2diff:/opt/tianyi/live2diff/deps:/opt/tianyi/vace-preview:/opt/tianyi/av-17.1
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.live2diff.infer "$@"
