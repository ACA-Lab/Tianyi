#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/transformers-4.51:/opt/tianyi/shape-vqvae:/opt/tianyi/openlrm/deps:/opt/tianyi/michelangelo/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.jade_vfusion3d.infer "$@"
