#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/arc2face:/opt/tianyi/arc2face/deps:/opt/tianyi/insightface:/opt/tianyi/hairfastgan/deps
export PYTORCH_ENABLE_SAME_RAND_A100=1
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.arc2face.infer "$@"
