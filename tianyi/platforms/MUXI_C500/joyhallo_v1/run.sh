#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/joyhallo:/opt/tianyi/joyhallo/deps:/opt/tianyi/vidxtend/deps:/opt/tianyi/insightface:/opt/tianyi/mvsplat/deps:/opt/tianyi/pixelsplat/deps:/opt/tianyi/latentsync/deps
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.joyhallo_v1.infer "$@"
