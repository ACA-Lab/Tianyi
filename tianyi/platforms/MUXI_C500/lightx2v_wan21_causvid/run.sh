#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/lightx-causal:/opt/tianyi/lightx2v
export DISABLE_PYTORCH_USE_FLASHATTN=1
export PYTORCH_ENABLE_SAME_RAND_A100=1
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.lightx2v_wan21_causvid.infer "$@"
