#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusion-as-shader:/opt/tianyi/diffusers-0.37.1:/opt/tianyi/transformers-4.57:/opt/tianyi/vace-preview
export TIANYI_MUXI_SHM_SIZE=16g
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.diffusion_as_shader.infer "$@"
