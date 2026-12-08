#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.37:/opt/tianyi/transformers-4.57:/opt/tianyi/peft-0.19
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.hyper_sdxl_8step_cfg.infer "$@"
