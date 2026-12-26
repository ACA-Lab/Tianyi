#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/meshanything:/opt/tianyi/meshanything/deps:/opt/tianyi/gigatime/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.meshanything.infer "$@"
