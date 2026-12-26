#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/phymotion:/opt/tianyi/transformers-4.57:/opt/tianyi/diffusers-0.35:/opt/tianyi/peft-0.19:/opt/tianyi/phymotion-deps:/opt/tianyi/vace-preview
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.phymotion_causal_forcing.infer "$@"
