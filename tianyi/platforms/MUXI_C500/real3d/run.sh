#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/real3d:/opt/tianyi/openlrm/deps:/opt/tianyi/clean-fid:/opt/tianyi/transformers-4.57
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.real3d.infer "$@"
