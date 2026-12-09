#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/tuneavideo/source:/opt/tianyi/tuneavideo/diffusers018:/opt/tianyi/tuneavideo/transformers426:/opt/tianyi/ltx23
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.tuneavideo_bear_guitar.infer "$@"
