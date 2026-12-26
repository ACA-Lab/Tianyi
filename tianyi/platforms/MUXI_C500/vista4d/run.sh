#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/vista4d:/opt/tianyi/vista4d/deps:/opt/tianyi/transformers-4.57:/opt/tianyi/flashvsr/deps:/opt/tianyi/krea2-diffsynth/deps:/opt/tianyi/stream-diffvsr/deps
export TIANYI_MUXI_SHM_SIZE=16g
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.vista4d.infer "$@"
