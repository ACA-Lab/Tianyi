#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
musev=/opt/tianyi/musev
export TIANYI_MUXI_PYTHONPATH="/workspace/tianyi/platforms/MUXI_C500/musev:$musev:$musev/MMCM:$musev/diffusers/src:$musev/controlnet_aux/src:$musev/ip-adapter:$musev/deps"
export TIANYI_MUXI_SHM_SIZE=12g
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.musev.infer "$@"
