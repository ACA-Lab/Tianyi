#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --lightx2v-wan-general -m tianyi.platforms.MLU_590.wan22_general_i2v_lora.infer "$@"
