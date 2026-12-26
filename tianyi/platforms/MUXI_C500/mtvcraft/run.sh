#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
mtv=/opt/tianyi/mtvcraft
sat=/opt/tianyi/cogvideo-sat
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_SHM_SIZE=16g
export TIANYI_MUXI_PYTHONPATH="/workspace:$mtv/mtv:$mtv/deps:$sat/deps:$sat/deepspeed-0.15.3:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/transformers-4.51:/opt/tianyi/humo/deps"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.mtvcraft.infer "$@"
