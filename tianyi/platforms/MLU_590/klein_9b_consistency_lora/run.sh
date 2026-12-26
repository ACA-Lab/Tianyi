#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --klein-9b-native -m tianyi.platforms.MLU_590.klein_9b_consistency_lora.infer "$@"
