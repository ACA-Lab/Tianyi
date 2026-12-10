#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.35:/opt/tianyi/transformers-4.57:/opt/tianyi/anyflow/deps
export TIANYI_MUXI_OMP_NUM_THREADS=8

exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.stereopilot.infer "$@"
