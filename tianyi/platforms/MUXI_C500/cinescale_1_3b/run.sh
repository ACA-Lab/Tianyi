#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/cinescale:/opt/tianyi/cinescale/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.cinescale_1_3b.infer "$@"
