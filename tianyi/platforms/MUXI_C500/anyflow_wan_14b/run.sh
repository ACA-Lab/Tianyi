#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/anyflow/wan14b:/opt/tianyi/anyflow/deps:/opt/tianyi/transformers-5.8:/opt/tianyi/flux-dev-edit:/opt/tianyi/diffusers-0.38
export TIANYI_MUXI_OMP_NUM_THREADS=4
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.anyflow_wan_14b.infer "$@"
