#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
motionstreamer=/opt/tianyi/motionstreamer
export TIANYI_MUXI_PYTHONPATH="$motionstreamer/src:$motionstreamer/deps:/opt/tianyi/da3"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.motionstreamer.infer "$@"
