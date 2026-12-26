#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/reloc3r:/opt/tianyi/da3:/opt/parquet19
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.reloc3r_512.infer "$@"
