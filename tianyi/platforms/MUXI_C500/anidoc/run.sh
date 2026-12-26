#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/anidoc/deps:/opt/tianyi/anidoc

if [ "${1:-}" = --evaluate ]; then
    shift
    exec "$root/scripts/run_muxic500.sh" -m evaluation.anidoc_motion.evaluate_MUXIC500 "$@"
fi
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.anidoc.infer "$@"
