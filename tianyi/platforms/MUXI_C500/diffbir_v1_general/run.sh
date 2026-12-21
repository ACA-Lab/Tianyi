#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffbir-v1:/opt/tianyi/diffbir-v1/deps:/opt/tianyi/lightningdit/deps:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/transformers-4.51:/opt/tianyi/modelscope142:/opt/tianyi/hairfastgan/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.diffbir_v1_general.infer "$@"
