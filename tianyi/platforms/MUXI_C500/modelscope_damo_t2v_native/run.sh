#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/modelscope142
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.modelscope_damo_t2v_native.infer "$@"
