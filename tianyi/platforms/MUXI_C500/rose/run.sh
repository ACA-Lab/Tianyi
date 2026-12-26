#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/rose:/opt/tianyi/rose/deps:/opt/tianyi/diffusers-0.35:/opt/tianyi/transformers-4.53:/opt/tianyi/transformers-4.51:/opt/tianyi/gigatime/deps:/opt/tianyi/vace-preview:/opt/tianyi/apple-sharp/deps:/opt/tianyi/da3
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.rose.infer "$@"
