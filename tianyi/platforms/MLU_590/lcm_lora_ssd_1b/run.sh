#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --lcm-img2img -m tianyi.platforms.MLU_590.lcm_lora_ssd_1b.infer "$@"
