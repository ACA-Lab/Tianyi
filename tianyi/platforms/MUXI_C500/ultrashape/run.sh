#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/ultrashape:/opt/tianyi/ultrashape/deps:/opt/tianyi/diffusers-0.37:/opt/tianyi/transformers-4.57:/opt/tianyi/triposg/deps:/opt/tianyi/diffree/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.ultrashape.infer "$@"
