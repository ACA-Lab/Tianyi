#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/flashvsr:/opt/tianyi/flashvsr/examples/WanVSR
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.flashvsr_v11_tiny.infer "$@"
