#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/lumen:/opt/tianyi/transformers-4.51:/opt/tianyi/vace-preview:/opt/tianyi/cinescale/deps:/opt/tianyi/pixart-caption
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.lumen.infer "$@"
