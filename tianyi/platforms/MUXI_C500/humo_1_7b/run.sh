#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/workspace:/opt/tianyi/humo:/opt/tianyi/humo/humo:/opt/tianyi/humo/deps:/opt/tianyi/transformers-4.51:/opt/tianyi/pixart-caption:/opt/tianyi/ltx23:/opt/tianyi/void/deps
export TIANYI_MUXI_OMP_NUM_THREADS=8
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.humo_1_7b.infer "$@"
