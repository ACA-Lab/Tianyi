#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
IFS=, read -r -a renders <<< "${MUXI_RENDER_DEVICES:-}"
if [ "${#renders[@]}" -ne 4 ]; then
    echo "Set MUXI_RENDER_DEVICES to four allocated render nodes." >&2
    exit 1
fi
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/lingbot-world-v2:/opt/tianyi/lingbot-world-v2/deps:/opt/tianyi/diffusers-0.35:/opt/tianyi/transformers-4.57
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_SHM_SIZE=32g
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m torch.distributed.run --standalone --nproc-per-node=4 \
    --module tianyi.platforms.MUXI_C500.lingbot_world_v2_causal_fast_diffusers.infer "$@"
