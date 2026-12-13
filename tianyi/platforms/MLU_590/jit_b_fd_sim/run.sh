#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --jit-b-fd-sim -m tianyi.platforms.MLU_590.jit_b_fd_sim.infer "$@"
