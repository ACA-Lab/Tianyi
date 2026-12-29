#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/consisid:/opt/sd1:/opt/wan:/opt/pixart
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.consisid_preview.infer "$@"
