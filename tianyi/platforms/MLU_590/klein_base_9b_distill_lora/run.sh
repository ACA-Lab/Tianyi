#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --klein-9b -m tianyi.platforms.MLU_590.klein_base_9b_distill_lora.infer "$@"
