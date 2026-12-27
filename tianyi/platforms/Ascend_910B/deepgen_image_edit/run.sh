#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/deepgen:/opt/sdxs:/opt/sd1:/opt/wan
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.deepgen_image_edit.infer "$@"
