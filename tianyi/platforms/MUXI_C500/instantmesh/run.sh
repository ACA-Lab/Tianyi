#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
model=tianyi.platforms.MUXI_C500.instantmesh.infer
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/instantmesh:/opt/tianyi/instantmesh/deps:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/openlrm/deps
PYTORCH_ENABLE_SAME_RAND_A100=1 "$root/scripts/run_muxic500.sh" -m "$model" views "$@"
exec "$root/scripts/run_muxic500.sh" --cpu -m "$model" mesh "$@"
