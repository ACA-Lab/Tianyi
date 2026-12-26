#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --krea2-turbo -m tianyi.platforms.MLU_590.krea_2_realism_lora.infer "$@"
