#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100 DISABLE_PYTORCH_USE_FLASHATTN
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/ditto:/opt/tianyi/ditto/deps:/opt/tianyi/krea2-diffsynth/deps
if [[ ${1:-} == --evaluate ]]; then
    shift
    exec "$root/scripts/run_muxic500.sh" -m evaluation.ivebench_ditto.evaluate_MUXIC500 "$@"
fi
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.ditto.infer "$@"
