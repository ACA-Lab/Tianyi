#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/libreflux:/opt/sdxl030:/opt/flux
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.libreflux.infer "$@"
