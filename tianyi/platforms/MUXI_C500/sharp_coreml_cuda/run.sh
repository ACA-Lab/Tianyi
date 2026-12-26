#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export DISABLE_PYTORCH_USE_FLASHATTN=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/apple-sharp/src:/opt/tianyi/apple-sharp:/opt/tianyi/apple-sharp/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.sharp_coreml_cuda.infer "$@"
