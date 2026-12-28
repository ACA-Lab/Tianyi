#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/hummingbird:/opt/tianyi/hummingbird/t2v/acceleration/t2v-turbo
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.amd_hummingbird_t2v.infer "$@"
