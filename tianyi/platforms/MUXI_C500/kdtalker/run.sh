#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/kdtalker/deps:/opt/tianyi/hunyuanportrait/deps:/opt/tianyi/liveportrait/deps:/opt/tianyi/humo/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.kdtalker.infer "$@"
