#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/reloc3r:/opt/tianyi/da3
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.reloc3r_512.infer "$@"
