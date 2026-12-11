#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
: "${MUXI_RENDER_DEVICES:?Set MUXI_RENDER_DEVICES to two allocated render nodes}"
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/mocha
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.mocha_demo.infer "$@"
