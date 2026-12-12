#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --icedit-normal -m tianyi.platforms.MLU_590.icedit_normal_lora.infer "$@"
