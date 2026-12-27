#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/eth3d:/opt/tianyi/vgg-ttt
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.vgg_ttt.infer "$@"
