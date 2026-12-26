#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/align3r:/opt/tianyi/align3r/third_party/ml-depth-pro/src:/opt/tianyi/align3r/deps:/opt/tianyi/da3
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.align3r_depthpro.infer "$@"
