#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/stable-animator:/opt/insightface
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.stable_animator.infer "$@"
