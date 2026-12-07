#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/wan21:/opt/tianyi/vace-preview:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wan21_native_t2v_1_3b.infer "$@"
