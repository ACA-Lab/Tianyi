#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/human3r/dinov2:/opt/tianyi/human3r/src:/opt/tianyi/human3r:/opt/tianyi/da3
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.human3r.infer "$@"
