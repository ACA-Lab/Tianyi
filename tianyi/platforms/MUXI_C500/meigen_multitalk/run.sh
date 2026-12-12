#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/meigen-multitalk:/opt/tianyi/meigen-multitalk/deps
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" --bash -c '
    export PATH="/opt/tianyi/meigen-multitalk/bin:$PATH"
    exec python3 -B -m tianyi.platforms.MUXI_C500.meigen_multitalk.infer "$@"
' meigen_multitalk "$@"
