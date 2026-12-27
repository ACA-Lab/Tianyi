#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/flux:/opt/sd1:/opt/sd15
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.glittering_portrait_kontext_lora.infer "$@"
