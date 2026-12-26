#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/wan22-diffusers:/opt/tianyi/diffusers-0.36:/opt/tianyi/accelerate-1.13:/opt/tianyi/peft-0.19:/opt/tianyi/transformers-4.51:/opt/tianyi/ltx23
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wan22_scat_i2v.infer "$@"
