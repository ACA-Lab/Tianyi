#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/open-sora-plan-v13:/opt/tianyi/open-sora-plan-v13/deps:/opt/tianyi/imageio-ffmpeg-0.4.9:/opt/tianyi/lumina-next:/opt/tianyi/vace-preview
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_SHM_SIZE=16g
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m torch.distributed.run --standalone --nproc-per-node=1 \
    --module tianyi.platforms.MUXI_C500.open_sora_plan_v13.infer "$@"
