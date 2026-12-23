#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/vggsfm:/opt/tianyi/vggsfm/deps:/opt/tianyi/benchmark-data:/opt/tianyi/hairfastgan/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.vggsfm.infer "$@"
