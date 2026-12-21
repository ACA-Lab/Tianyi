#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
cinemo=/opt/tianyi/cinemo
export TIANYI_MUXI_PYTHONPATH="$cinemo:$cinemo/pipelines:$cinemo/models:$cinemo/deps:/opt/tianyi/transformers-4.51:/opt/tianyi/imageio-2.38"
export TIANYI_MUXI_OMP_NUM_THREADS=8
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.cinemo.infer "$@"
