#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/videocof/deps:/opt/tianyi/stream-diffvsr/deps:/opt/tianyi/transformers-4.57:/opt/tianyi/diffusers-0.35:/opt/tianyi/cinescale/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.videocof.infer "$@"
