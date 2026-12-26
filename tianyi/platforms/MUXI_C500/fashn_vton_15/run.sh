#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/fashn-vton/deps:/opt/tianyi/fashn-vton/src
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.fashn_vton_15.infer "$@"
