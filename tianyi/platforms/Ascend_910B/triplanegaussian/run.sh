#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/triplanegaussian:/opt/tianyi/triplanegaussian/point-e:/opt/tianyi/one2345/deps:/opt/tianyi/wam
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.triplanegaussian.infer "$@"
