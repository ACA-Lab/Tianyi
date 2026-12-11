#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/pusa-wan22:/opt/tianyi/krea2-diffsynth/deps:/opt/tianyi/lightx2v
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.pusa_wan22_v1.infer "$@"
