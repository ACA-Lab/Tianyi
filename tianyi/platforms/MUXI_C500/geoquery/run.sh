#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/geoquery/src:/opt/tianyi/geoquery:/opt/tianyi/geoquery/python:/opt/tianyi/humo/deps:/opt/tianyi/stream-diffvsr/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.geoquery.infer "$@"
