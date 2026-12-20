#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH=/workspace:/opt/tianyi/stdgen:/opt/tianyi/stdgen/deps:/opt/tianyi/triplanegaussian/deps:/opt/tianyi/hunyuan3d2/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.stdgen.infer "$@"
