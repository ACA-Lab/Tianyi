#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/spandrel042:/opt/tianyi/hairfastgan/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.clearreality_v1.infer "$@"
