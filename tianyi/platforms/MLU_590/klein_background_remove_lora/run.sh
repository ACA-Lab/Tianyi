#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --klein-background-remove -m tianyi.platforms.MLU_590.klein_background_remove_lora.infer "$@"
