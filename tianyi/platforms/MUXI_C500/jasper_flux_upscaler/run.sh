#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.35:/opt/tianyi/stream-diffvsr/deps:/opt/tianyi/transformers-4.57:/opt/tianyi/peft-0.19:/opt/tianyi/clean-fid
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.jasper_flux_upscaler.infer "$@"
