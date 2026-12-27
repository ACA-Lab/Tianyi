#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/svg-t2i
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.svg_t2i.infer "$@"
