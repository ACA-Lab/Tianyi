#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.35:/opt/tianyi/transformers-4.57:/opt/tianyi/accelerate-1.13:/opt/tianyi/ltx23:/opt/tianyi/vace-preview
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.nvidia_wan22_t2v_a14b_nvfp4.infer "$@"
