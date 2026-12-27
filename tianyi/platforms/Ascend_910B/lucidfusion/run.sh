#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/lucidfusion:/opt/sd1:/opt/comfy-qwen
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.lucidfusion.infer "$@"
