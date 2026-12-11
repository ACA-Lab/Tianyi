#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sdxl-lora039-no-tf32 -m tianyi.platforms.MLU_590.coloringbook_redmond_v2.infer "$@"
