#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
runtime=/opt/tianyi/lingbot-world-v2
export TIANYI_MUXI_PYTHONPATH="$runtime/c500:$runtime/deps:/opt/tianyi/imgedit-judge:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51"
export TIANYI_MUXI_SHM_SIZE=16g
export TIANYI_MUXI_OMP_NUM_THREADS=8
export PYTORCH_ENABLE_SAME_RAND_A100=1
exec "$root/scripts/run_muxic500.sh" --bash -c '
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OPENBLAS_NUM_THREADS=4
    exec python3 -B -m torch.distributed.run --standalone --nproc-per-node=1 \
        --module tianyi.platforms.MUXI_C500.lingbot_world_v2_causal_fast.infer "$@"
' lingbot_world_v2_causal_fast "$@"
