#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/one-to-all/video-generation:/opt/tianyi/one-to-all/runtime-14b:/opt/tianyi/one-to-all/deps:/opt/tianyi/transformers-4.57
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.one_to_all_14b.infer "$@"
