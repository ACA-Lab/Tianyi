#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export MCDNN_USE_DETERMINISTIC_ALGO=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.35:/opt/tianyi/httpx-0.28
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.cool_japan_diffusion_for_learning_2_0.infer "$@"
