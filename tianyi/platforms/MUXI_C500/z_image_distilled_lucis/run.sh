#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/peft-0.19:/opt/tianyi/diffusers-0.38:/opt/tianyi/transformers-4.57:/opt/tianyi/wan21-wrapper-runtime:/opt/tianyi/httpx-0.28
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.z_image_distilled_lucis.infer "$@"
