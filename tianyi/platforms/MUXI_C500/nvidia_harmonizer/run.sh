#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export MCDNN_USE_DETERMINISTIC_ALGO=1
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.nvidia_harmonizer.infer "$@"
