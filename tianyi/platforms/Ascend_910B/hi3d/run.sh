#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/hi3d:/opt/tianyi/hi3d/deps:/opt/sd15:/opt/lightning19:/opt/tianyi/one2345/deps
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.hi3d.infer "$@"
