#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_SHM_SIZE=12g
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/lingbot-nf4:/opt/tianyi/vace-preview
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.lingbot_world_base_cam_nf4.infer "$@"
