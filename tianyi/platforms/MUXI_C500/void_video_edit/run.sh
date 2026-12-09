#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/void:/opt/tianyi/void/deps:/opt/tianyi/diffusers-0.35:/opt/tianyi/transformers-4.57:/opt/tianyi/vace-preview:/opt/tianyi/gigatime/deps:/opt/tianyi/da3:/opt/tianyi/stream-diffvsr/deps:/opt/tianyi/hairfastgan/deps
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.void_video_edit.infer "$@"
