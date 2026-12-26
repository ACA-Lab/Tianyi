#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sd15-lora036 -m tianyi.platforms.MLU_590.ikuseiso_miorine_lora.infer "$@"
