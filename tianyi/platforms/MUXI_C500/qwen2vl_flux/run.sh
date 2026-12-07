#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen2vl-flux:/opt/tianyi/qwen2vl-flux/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.qwen2vl_flux.infer "$@"
