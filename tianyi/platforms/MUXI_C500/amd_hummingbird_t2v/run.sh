#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
hummingbird=/opt/tianyi/hummingbird
export TIANYI_MUXI_PYTHONPATH="$hummingbird/t2v/acceleration/t2v-turbo:$hummingbird/deps:/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/transformers-4.57"
export TIANYI_MUXI_OMP_NUM_THREADS=8
export PYTORCH_ENABLE_SAME_RAND_A100=1

exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.amd_hummingbird_t2v.infer "$@"
