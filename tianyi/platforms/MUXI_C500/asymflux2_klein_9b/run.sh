#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/lakonlab:/opt/tianyi/lakonlab/deps:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/transformers-5.8:/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/sana-deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.asymflux2_klein_9b.infer "$@"
