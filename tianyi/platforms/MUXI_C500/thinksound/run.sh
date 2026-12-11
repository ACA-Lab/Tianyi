#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/workspace:/opt/tianyi/thinksound:/opt/tianyi/thinksound/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.thinksound.infer "$@"
