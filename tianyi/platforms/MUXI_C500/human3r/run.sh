#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
human3r=/opt/tianyi/human3r
export TIANYI_MUXI_PYTHONPATH="$human3r:$human3r/src:$human3r/deps:/opt/tianyi/da3:/opt/tianyi/qwen-edit-sdpa"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.human3r.infer "$@"
