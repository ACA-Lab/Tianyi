#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/lbm/src:/opt/tianyi/lbm/deps:/opt/tianyi/diffusers-0.32
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.lbm_relighting.infer "$@"
