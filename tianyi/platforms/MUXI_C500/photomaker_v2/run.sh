#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_OMP_NUM_THREADS=4
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/photomaker:/opt/tianyi/diffusers-0.37:/opt/tianyi/qwen-edit:/opt/tianyi/imgedit-judge:/opt/tianyi/accelerate-1.13:/opt/tianyi/insightface:/opt/tianyi/da3:/opt/tianyi/hairfastgan/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.photomaker_v2.infer "$@"
