#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/instantid:/opt/tianyi/insightface:/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/httpx-0.28:/opt/tianyi/da3:/opt/tianyi/hairfastgan/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.instantid.infer "$@"
