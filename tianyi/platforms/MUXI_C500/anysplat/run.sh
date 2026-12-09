#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/anysplat:/opt/tianyi/anysplat/deps:/opt/tianyi/mvsplat/deps:/opt/tianyi/apple-sharp/deps
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.anysplat.infer "$@"
