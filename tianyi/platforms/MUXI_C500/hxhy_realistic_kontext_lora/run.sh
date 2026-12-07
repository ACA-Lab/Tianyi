#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.hxhy_realistic_kontext_lora.infer "$@"
