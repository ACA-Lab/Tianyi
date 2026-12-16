#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
IFS=, read -r -a renders <<< "${MUXI_RENDER_DEVICES:-}"
if [ "${#renders[@]}" -ne 2 ]; then
    echo "Set MUXI_RENDER_DEVICES to two allocated render nodes." >&2
    exit 1
fi
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/hunyuan-video-fp8:/opt/tianyi/diffusers-0.35:/opt/tianyi/peft-0.19:/opt/tianyi/accelerate-1.13:/opt/tianyi/transformers-4.57
exec "$root/scripts/run_muxic500.sh" -m torch.distributed.run --standalone --nproc-per-node=2 \
    -m tianyi.platforms.MUXI_C500.hunyuan_video_fp8.infer "$@"
