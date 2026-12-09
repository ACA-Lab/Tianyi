#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/rolling-forcing:/opt/tianyi/rolling-forcing-deps:/opt/tianyi/transformers-4.51:/opt/tianyi/diffusers-0.36:/opt/tianyi/vace-preview
export TOKENIZERS_PARALLELISM=false
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.rolling_forcing.infer "$@"
