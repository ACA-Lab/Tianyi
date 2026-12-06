#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux2-small-decoder -m tianyi.platforms.MLU_590.flux2_small_decoder.infer "$@"
