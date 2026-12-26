#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_OMP_NUM_THREADS=2
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/followyourpose:/opt/tianyi/tuneavideo/transformers426:/opt/tianyi/tuneavideo/diffusers011:/opt/tianyi/qr-art
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.followyourpose.infer "$@"
