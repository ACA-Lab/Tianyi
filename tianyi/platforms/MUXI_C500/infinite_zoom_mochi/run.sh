#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/mochi-native/src:/opt/tianyi/mochi-native/deps:/opt/tianyi/transformers-4.57:/opt/tianyi/lightx2v:/opt/tianyi/humo/deps
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.infinite_zoom_mochi.infer "$@"
