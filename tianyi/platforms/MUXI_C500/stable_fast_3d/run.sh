#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/stable-fast-3d:/opt/tianyi/stable-fast-3d/deps:/opt/tianyi/transformers-4.51:/opt/tianyi/diffusers-0.36
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.stable_fast_3d.infer "$@"
