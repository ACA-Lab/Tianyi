#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/tuneavideo/source:/opt/tianyi/tuneavideo/diffusers018:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/transformers-4.51:/opt/tianyi/ltx23
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.tuneavideo_redshift_man_skiing.infer "$@"
