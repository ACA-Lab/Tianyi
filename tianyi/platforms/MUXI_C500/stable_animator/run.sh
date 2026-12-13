#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/workspace:/opt/tianyi/stable-animator:/opt/tianyi/stable-animator/deps:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.38:/opt/tianyi/transformers-4.57:/opt/tianyi/accelerate-1.15:/opt/tianyi/insightface:/opt/tianyi/da3:/opt/tianyi/ltx23:/opt/tianyi/clean-fid:/opt/tianyi/humo/deps:/opt/tianyi/httpx-0.28
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.stable_animator.infer "$@"
