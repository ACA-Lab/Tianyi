#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/fd-loss:/opt/tianyi/wam
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.jit_b_fd_sim.infer "$@"
