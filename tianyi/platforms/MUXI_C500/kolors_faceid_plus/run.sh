#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/kolors-faceid-plus:/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/hunyuanportrait/deps:/opt/tianyi/insightface:/opt/tianyi/da3:/opt/tianyi/hairfastgan/deps
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.kolors_faceid_plus.infer "$@"
