#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux2-klein-fp8 -m tianyi.platforms.MLU_590.flux2_klein_base_4b_fp8_edit.infer "$@"
