#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export DISABLE_PYTORCH_USE_FLASHATTN=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/vgg-ttt:/opt/tianyi/mapanything/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.vgg_ttt.infer "$@"
