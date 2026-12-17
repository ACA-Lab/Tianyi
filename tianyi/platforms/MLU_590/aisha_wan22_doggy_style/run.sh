#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wan22-dual-lora -m tianyi.platforms.MLU_590.aisha_wan22_doggy_style.infer "$@"
