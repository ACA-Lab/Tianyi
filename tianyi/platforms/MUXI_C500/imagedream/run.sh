#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_SHM_SIZE=16g
export TIANYI_MUXI_OMP_NUM_THREADS=4
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/imagedream:/opt/tianyi/imagedream/scripts:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/transformers-4.51:/opt/tianyi/modelscope142:/opt/tianyi/diffree/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.imagedream.infer "$@"
