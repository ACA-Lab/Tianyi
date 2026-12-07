#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/rudalle:/opt/tianyi/rudalle/deps:/opt/tianyi/transformers-4.51:/opt/tianyi/videocof/deps:/opt/tianyi/stream-diffvsr/deps:/opt/tianyi/mvsplat/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.rudalle_malevich.infer "$@"
