#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
musev=/opt/tianyi/musev
export TIANYI_ASCEND_PYTHONPATH="/workspace:$musev:$musev/MMCM:$musev/diffusers/src:$musev/ip-adapter:$musev/deps"
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.musev.infer "$@"
