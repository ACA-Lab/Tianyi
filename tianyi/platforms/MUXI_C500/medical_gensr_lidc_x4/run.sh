#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/medical-sr:/opt/tianyi/da3
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.medical_gensr_lidc_x4.infer "$@"
