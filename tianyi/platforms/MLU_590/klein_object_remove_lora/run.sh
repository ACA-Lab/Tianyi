#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux2-klein-lora -m tianyi.platforms.MLU_590.klein_object_remove_lora.infer "$@"
