#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_OMP_NUM_THREADS=4
export TIANYI_MUXI_PYTHONPATH=/workspace:/opt/tianyi/one2345:/opt/tianyi/one2345/deps:/opt/tianyi/zero123:/opt/tianyi/triplanegaussian/deps
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.one2345.infer "$@"
