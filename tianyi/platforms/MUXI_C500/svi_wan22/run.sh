#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/svi-wan22:/opt/tianyi/transformers-4.57:/opt/tianyi/cinescale/deps:/opt/tianyi/krea2-diffsynth/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.svi_wan22.infer "$@"
