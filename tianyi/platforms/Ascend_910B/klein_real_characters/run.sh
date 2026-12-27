#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/klein039:/opt/kleinkv
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.klein_real_characters.infer "$@"
