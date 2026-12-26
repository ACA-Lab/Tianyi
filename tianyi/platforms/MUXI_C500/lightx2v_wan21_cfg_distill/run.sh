#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100 DISABLE_PYTORCH_USE_FLASHATTN
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/lightx-distill:/opt/tianyi/gguf-0.19:/opt/tianyi/lightx2v-wan22-runtime:/opt/tianyi/lightx2v
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.lightx2v_wan21_cfg_distill.infer "$@"
