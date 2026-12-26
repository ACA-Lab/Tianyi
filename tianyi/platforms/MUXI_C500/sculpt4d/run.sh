#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/workspace/tianyi/platforms/MUXI_C500/sculpt4d:/opt/tianyi/sculpt4d:/opt/tianyi/sculpt4d/deps:/opt/tianyi/transformers-4.57:/opt/tianyi/accelerate-1.13:/opt/tianyi/peft-0.19:/opt/tianyi/hunyuan3d2/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.sculpt4d.infer "$@"
