#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/lm-eval
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.llm_jp_3_1_8b.infer "$@"
