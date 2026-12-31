#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/cogvideo-sat/deps:/opt/sd1:/opt/kleinkv:/opt/wan:/opt/comfy
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.models.cogvideox15_5b_sat.infer "$@"
