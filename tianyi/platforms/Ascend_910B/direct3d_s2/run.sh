#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/direct3d-s2:/opt/tianyi/mapanything/dinov2:/opt/tianyi/imm:/opt/tianyi/triposg:/opt/sd1:/opt/sd15
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.direct3d_s2.infer "$@"
