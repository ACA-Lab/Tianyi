#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/nava:/opt/tianyi/nava/deps:/opt/flux:/opt/sd1:/opt/wan:/opt/pixart
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.models.nava.infer "$@"
