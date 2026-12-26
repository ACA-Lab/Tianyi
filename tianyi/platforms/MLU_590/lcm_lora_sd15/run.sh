#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --imgedit -m tianyi.platforms.MLU_590.lcm_lora_sd15.infer "$@"
