#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/transformers-5.8:/opt/tianyi/flux-dev-edit:/opt/tianyi/accelerate-1.15:/opt/tianyi/diffusers-0.38
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.flux_dev_edit_v0.infer "$@"
