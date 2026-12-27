#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/wavedit:/opt/tianyi/wavedit/deps:/opt/tianyi/wavedit/medicalnet:/opt/comfy-qwen:/opt/tianyi/wam:/workspace
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.wavedit.infer "$@"
