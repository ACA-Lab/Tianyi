#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/anysplat:/opt/tianyi/zipmo:/opt/tianyi/da3
exec "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.anysplat.infer "$@"
