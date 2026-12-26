#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/flux-dev-edit:/opt/tianyi/transformers-5.8:/opt/tianyi/diffusers-0.39-stock
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.krea_2_realism_lora.infer "$@"
