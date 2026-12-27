#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/dsine:/opt/wan
exec bash "$root/scripts/run_ascend910b.sh" --bash tianyi/models/dsine/author_source.sh python -m tianyi.platforms.Ascend_910B.dsine.infer "$@"
