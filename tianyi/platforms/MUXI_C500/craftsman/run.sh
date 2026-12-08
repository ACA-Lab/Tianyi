#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/craftsman:/opt/tianyi/craftsman/deps:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/clean-fid:/opt/tianyi/mvsplat/deps:/opt/tianyi/openlrm/deps:/opt/tianyi/hairfastgan/deps
exec "$root/scripts/run_muxic500.sh" --bash -c 'TMPDIR=/outputs exec python3 -B "$@"' \
    python3 -m tianyi.platforms.MUXI_C500.craftsman.infer "$@"
