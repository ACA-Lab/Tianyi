#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/typing-extensions:/opt/tianyi/whitebox
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.keras_zero_dce.infer "$@"
