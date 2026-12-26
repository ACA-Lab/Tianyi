#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/parquet19
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.vqgan_imagenet_f16_16384.infer "$@"
