#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/sdnq:/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/stream-diffvsr/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.z_image_turbo_sdnq_uint4.infer "$@"
