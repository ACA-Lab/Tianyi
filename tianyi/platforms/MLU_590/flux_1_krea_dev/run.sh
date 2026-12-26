#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux-model-offload -m tianyi.platforms.MLU_590.flux_1_krea_dev.infer "$@"
