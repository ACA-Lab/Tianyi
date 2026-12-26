#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASSET_DIR=${TIANYI_ASSET_DIR:-"$root/outputs"}
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.32:/opt/tianyi/tokenizers-0.21.2:/opt/tianyi/stabledelight/deps:/opt/tianyi/accelerate-1.13:/opt/tianyi/peft-0.21:/opt/tianyi/skyreels-v1:/opt/tianyi/skyreels-v1/para
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.skyreels_v1_hunyuan_t2v.infer "$@"
