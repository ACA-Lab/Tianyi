#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
IFS=, read -r -a renders <<< "${MUXI_RENDER_DEVICES:-}"
if [ "${#renders[@]}" -ne 4 ]; then
    echo "Set MUXI_RENDER_DEVICES to four render nodes in one XLink group." >&2
    exit 1
fi
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/morphic-frames-to-video:/opt/tianyi/vace-preview
export TIANYI_MUXI_SHM_SIZE=48g
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m torch.distributed.run --standalone --nproc-per-node=4 \
    --module tianyi.platforms.MUXI_C500.morphic_frames_to_video.infer "$@"
