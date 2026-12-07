#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/openlrm:/opt/tianyi/openlrm/deps:/opt/tianyi/transformers-4.51
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.openlrm_obj_large.infer "$@"
