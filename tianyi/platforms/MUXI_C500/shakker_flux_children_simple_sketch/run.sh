#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.39:/opt/tianyi/peft-0.17:/opt/tianyi/transformers-4.57:/opt/tianyi/accelerate-1.15
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.shakker_flux_children_simple_sketch.infer "$@"
