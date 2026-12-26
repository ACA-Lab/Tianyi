#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ideogram4-fp8 -m tianyi.platforms.MLU_590.ideogram_4_unconditional_lora.infer "$@"
