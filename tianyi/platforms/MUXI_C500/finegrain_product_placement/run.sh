#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/finegrain-placement/deps:/opt/tianyi/finegrain-placement/src:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/qwen-edit:/opt/tianyi/accelerate-1.15
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.finegrain_product_placement.infer "$@"
