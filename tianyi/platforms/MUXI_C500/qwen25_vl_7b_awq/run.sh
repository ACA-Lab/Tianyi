#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/autoawq:/opt/tianyi/lm-eval
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.qwen25_vl_7b_awq.infer "$@"
