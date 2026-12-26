#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/easyvolcap:/opt/tianyi/easyvolcap/deps:/opt/tianyi/gigatime/deps
exec "$root/scripts/run_muxic500.sh" --bash -c 'TMPDIR=/outputs exec python3 -B "$@"' \
    python3 -m tianyi.platforms.MUXI_C500.easyvolcap.infer "$@"
