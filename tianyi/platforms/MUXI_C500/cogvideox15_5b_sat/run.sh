#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
sat=/opt/tianyi/cogvideo-sat
export TIANYI_MUXI_PYTHONPATH="$sat/deps:$sat/deepspeed-0.15.3:$sat/sat"
export TIANYI_MUXI_OMP_NUM_THREADS=4
export TIANYI_MUXI_SHM_SIZE=32g
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.cogvideox15_5b_sat.infer "$@"
