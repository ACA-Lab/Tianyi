#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/nv-generate:/opt/tianyi/nv-generate/radimagenet:/opt/tianyi/nv-generate/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.nv_generate_mr_brain.infer "$@"
