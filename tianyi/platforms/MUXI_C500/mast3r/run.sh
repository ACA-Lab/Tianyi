#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/mast3r:/opt/tianyi/michelangelo/deps:/opt/tianyi/wam:/opt/tianyi/facexlib-retinaface/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.mast3r.infer "$@"
