#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.37.1:/opt/tianyi/transformers-4.51:/opt/tianyi/anyflow/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.followcam_redmond_wan.infer "$@"
