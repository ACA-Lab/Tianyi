#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
: "${MUXI_RENDER_DEVICES:?Set MUXI_RENDER_DEVICES to two allocated render nodes}"
export TIANYI_MUXI_SHM_SIZE=32g
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/scail2-sat:/opt/tianyi/scail2-sat/deps:/opt/tianyi/ltx23
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.scail2_sat.infer "$@"
