#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/peft019:/opt/sdxs
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.ltx23_distilled_diffusers_i2v.infer "$@"
