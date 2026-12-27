#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/sd1:/opt/sd15
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.realistic_vision_v3_0_vae.infer "$@"
