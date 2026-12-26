#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --apple-sharp -m tianyi.platforms.MLU_590.sharp_coreml_cuda.infer "$@"
